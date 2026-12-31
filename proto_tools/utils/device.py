"""Detect accelerators and resolve which devices a tool can use.

Each accelerator kind in :data:`ACCELERATOR_KINDS` has one :class:`AcceleratorProbe`. NVIDIA GPUs
(``cuda``) are read through nvidia-smi or the CUDA driver, and the Apple GPU (``mps``) through
``sysctl`` and ``ioreg``. Neither imports torch, so the orchestrator works without it. GPU work runs
in isolated tool environments that have their own torch.
"""

import ctypes
import functools
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeGuard, get_args

logger = logging.getLogger(__name__)


def _run_nvidia_smi_query(*args: str) -> str | None:
    """Run nvidia-smi query, returning stdout or None on failure."""
    try:
        result = subprocess.run(
            ["nvidia-smi", *list(args)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout if result.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


# Accelerator kinds, in the order a "gpu" request tries them and visible_gpus lists them.
ACCELERATOR_KINDS: tuple[str, ...] = ("cuda", "mps")


def unknown_accelerator_kinds(kinds: Iterable[str | None]) -> tuple[str, ...]:
    """Return the names in ``kinds`` that are not in :data:`ACCELERATOR_KINDS`.

    ``None`` means "any kind" and is never reported. Names keep the caller's order with
    duplicates collapsed, so a message built from the result lists each bad name once.

    Callers that gate on an accelerator kind use this to reject a misspelling where it is
    cheap to check, rather than inside a device probe they may skip. Test suites in this
    repo and in downstream repos validate ``uses_gpu(kind=...)`` markers through it.

    Args:
        kinds (Iterable[str | None]): Candidate accelerator kind names.

    Returns:
        tuple[str, ...]: The unrecognized names, in order, without duplicates.

    Examples:
        >>> unknown_accelerator_kinds(["cuda", None, "cude", "cude"])  # ('cude',)
        ('cude',)
    """
    return tuple(dict.fromkeys(kind for kind in kinds if kind is not None and kind not in ACCELERATOR_KINDS))


# Comma-separated accelerator kinds that this process and its workers treat as absent, e.g. "mps".
HIDDEN_ACCELERATORS_ENV_VAR = "PROTO_HIDDEN_ACCELERATORS"


def hidden_accelerators() -> frozenset[str]:
    """Return accelerator kinds hidden via ``PROTO_HIDDEN_ACCELERATORS`` (treated as absent)."""
    raw = os.environ.get(HIDDEN_ACCELERATORS_ENV_VAR, "")
    return frozenset(kind for part in raw.split(",") if (kind := part.strip().lower()))


@dataclass(frozen=True)
class DeviceSpec:
    """Structured result from :func:`parse_device_string`.

    Attributes:
        kind (str): ``"cpu"``, an accelerator kind (``"cuda"``, ``"mps"``), ``"modal"``, or ``"gpu"``
            (any accelerator, not yet resolved).
        devices (list[str] | None): Explicit device IDs when provided (e.g. ``["cuda:0"]``),
            ``None`` for auto-allocate GPUs.
        count (int): Number of GPUs requested (always 1 for cpu and remote devices).
    """

    kind: str
    devices: list[str] | None
    count: int


@dataclass(frozen=True)
class GPUDevice:
    """A single visible accelerator.

    Attributes:
        kind (str): Accelerator kind (e.g., ``"cuda"`` or ``"mps"``).
        index (int): Logical (visible) index within that kind.
    """

    kind: str
    index: int

    def __str__(self) -> str:
        """Return the ``kind:index`` device string (e.g., ``"cuda:0"``)."""
        return f"{self.kind}:{self.index}"


@dataclass(frozen=True)
class GPUMemory:
    """Memory snapshot for one accelerator on this machine, used for display.

    Attributes:
        kind (str): Accelerator kind.
        index (int): Physical index (matching nvidia-smi for CUDA), ignoring visibility filters.
        name (str): Device model name.
        total_bytes (int): Total usable memory in bytes. On unified-memory GPUs (Apple silicon,
            NVIDIA GB10), this is the machine's total RAM.
        used_bytes (int): Memory currently used across all processes on this device.
    """

    kind: str
    index: int
    name: str
    total_bytes: int
    used_bytes: int

    @property
    def free_bytes(self) -> int:
        """Return unused memory in bytes.

        On unified-memory GPUs this ignores CPU allocations, so it is an upper bound.
        """
        return max(self.total_bytes - self.used_bytes, 0)


def get_gpu_compute_modes() -> list[str]:
    """Return the compute mode for each GPU via nvidia-smi.

    Returns:
        list[str]: List of mode strings per GPU (e.g. ``["Exclusive_Process", "Default"]``).
            Empty list if nvidia-smi is unavailable.
    """
    out = _run_nvidia_smi_query("--query-gpu=compute_mode", "--format=csv,noheader")
    if out is None:
        return []
    return [line.strip() for line in out.strip().splitlines() if line.strip()]


def is_exclusive_process_mode() -> bool:
    """Return True if any GPU reports ``Exclusive_Process`` compute mode."""
    return any(m == "Exclusive_Process" for m in get_gpu_compute_modes())


# CUDA context-acquisition failures (cached by the backend, so the worker is retired; retried
# under Exclusive_Process as a transient handoff race). Uses JAX's stable message prefix.
_GPU_ACQUISITION_ERROR_SIGNATURES = (
    "no visible gpu devices",
    "failed call to cuinit",
    "cuda-capable device(s) is/are busy or unavailable",
    "unable to initialize backend 'cuda'",
)

# Context-destroying CUDA runtime faults (torch "CUDA error:" and specific XLA driver enums,
# excluding recoverable torch OOM and CUDA_ERROR_NO_DEVICE).
_POISONED_CUDA_CONTEXT_SIGNATURES = (
    "cuda error:",
    "cuda_error_illegal_address",
    "cuda_error_launch_failed",
    "cuda_error_misaligned_address",
    "cuda_error_assert",
    "cuda_error_ecc_uncorrectable",
)


def _error_text(error: object) -> str:
    """Flatten an exception or message into one lowercase blob for signature matching.

    For exceptions, collects the message, any subprocess ``stderr``/``output``, and the
    ``__cause__``/``__context__`` chain, so a signature is caught whether it lands in ``str(exc)``
    (persistent-worker path) or only in ``CalledProcessError.stderr`` (one-shot subprocess path).

    Args:
        error (object): Exception or message string to flatten.

    Returns:
        str: Lowercased text of the error and everything it carries.
    """
    parts: list[str] = []
    if isinstance(error, BaseException):
        current: BaseException | None = error
        depth = 0
        while current is not None and depth < 5:
            parts.append(str(current))
            for attr in ("stderr", "output"):
                value = getattr(current, attr, None)
                if value:
                    parts.append(value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value))
            current = current.__cause__ or current.__context__
            depth += 1
    else:
        parts.append(str(error))
    return " ".join(parts).lower()


def _matches_signature(error: object, signatures: tuple[str, ...]) -> bool:
    """Report whether any of *signatures* appears in *error*'s flattened text."""
    text = _error_text(error)
    return any(signature in text for signature in signatures)


def is_gpu_acquisition_error(error: object) -> bool:
    """Return True if *error* is a GPU context-acquisition failure.

    Matches cuInit failures, "No visible GPU devices", a busy or unavailable device, and any JAX
    "Unable to initialize backend 'cuda'" error. Accepts an exception or a message string.
    """
    return _matches_signature(error, _GPU_ACQUISITION_ERROR_SIGNATURES)


def leaves_worker_unusable(error: object) -> bool:
    """Return True if *error* means the process that raised it can no longer serve GPU work.

    Either the backend cached a context-acquisition failure, or a runtime fault destroyed the
    context outright. Both make every later request on that process fail, so the caller's remedy
    is the same: retire it and let the next request start a fresh one.
    """
    return _matches_signature(error, _GPU_ACQUISITION_ERROR_SIGNATURES + _POISONED_CUDA_CONTEXT_SIGNATURES)


def number_of_physical_gpus() -> int:
    """Return the number of physical NVIDIA GPUs, ignoring ``CUDA_VISIBLE_DEVICES``.

    Queries nvidia-smi, falling back to the CUDA driver when nvidia-smi is not installed.

    Returns:
        int: Number of physical GPUs, or 0 if none can be listed.

    Example:
        >>> number_of_physical_gpus()  # On 8-GPU machine
        8
        >>> # CUDA_VISIBLE_DEVICES doesn't affect this function
        >>> os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"
        >>> number_of_physical_gpus()  # Still returns all physical GPUs
        8
    """
    return len(_cuda_inventory() or [])


# Lists each GPU's index and UUID through the driver, in nvidia-smi's (PCI bus) order.
_LIBCUDA_INVENTORY_SCRIPT = """
import ctypes
cuda = ctypes.CDLL("libcuda.so.1")
count, handle = ctypes.c_int(), ctypes.c_int()
if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)):
    raise SystemExit(1)
for i in range(count.value):
    uuid = (ctypes.c_ubyte * 16)()
    if cuda.cuDeviceGet(ctypes.byref(handle), i) or cuda.cuDeviceGetUuid_v2(uuid, handle):
        raise SystemExit(1)
    h = bytes(uuid).hex()
    print(f"{i}, GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}")
"""

_LIBCUDA_INVENTORY: dict[str, list[tuple[int, str]] | None] = {}  # the driver's answer, kept for the process


def forget_libcuda_inventory() -> None:
    """Clear the cached CUDA driver inventory so the next query re-probes the driver."""
    _LIBCUDA_INVENTORY.clear()


def _libcuda_inventory() -> list[tuple[int, str]] | None:
    """Return ``(index, uuid)`` for each NVIDIA GPU via the CUDA driver, ignoring ``CUDA_VISIBLE_DEVICES``.

    Fallback for containers with CUDA libraries but no ``nvidia-smi``. Probing runs in a
    subprocess so this process never initializes a CUDA context. Results (including misses) are
    cached for the process lifetime; cold-start retries clear the cache first.

    Returns:
        list[tuple[int, str]] | None: ``(index, uuid)`` pairs, or None if the driver is absent,
            fails, or reports no GPUs.
    """
    if "gpus" in _LIBCUDA_INVENTORY:
        return _LIBCUDA_INVENTORY["gpus"]
    _LIBCUDA_INVENTORY["gpus"] = _query_libcuda_inventory()
    return _LIBCUDA_INVENTORY["gpus"]


def _query_libcuda_inventory() -> list[tuple[int, str]] | None:
    """Probe the CUDA driver in a subprocess; return None if absent, failing, or empty."""
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", _LIBCUDA_INVENTORY_SCRIPT],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    gpus = _parse_inventory(result.stdout) if result.returncode == 0 else []
    return gpus or None


def _parse_inventory(out: str) -> list[tuple[int, str]]:
    """Parse ``index, uuid`` lines."""
    gpus = []
    for line in out.strip().splitlines():
        index, _, uuid = (part.strip() for part in line.partition(","))
        if index.isdigit():
            gpus.append((int(index), uuid))
    return gpus


def _cuda_inventory() -> list[tuple[int, str]] | None:
    """Return ``(index, uuid)`` for each physical NVIDIA GPU, ignoring ``CUDA_VISIBLE_DEVICES``.

    Uses ``nvidia-smi`` first and falls back to the CUDA driver if ``nvidia-smi`` is absent.
    Returns None immediately on macOS.

    Returns:
        list[tuple[int, str]] | None: ``(index, uuid)`` pairs, or None if neither source works.
    """
    if platform.system() == "Darwin":
        return None
    out = _run_nvidia_smi_query("--query-gpu=index,uuid", "--format=csv,noheader")
    return _libcuda_inventory() if out is None else _parse_inventory(out)


def parse_cuda_visible_devices(raw: str | None, gpus: list[tuple[int, str]] | None = None) -> list[str] | None:
    """Parse ``CUDA_VISIBLE_DEVICES`` into the entries CUDA honours, in ``cuda:N`` order.

    CUDA scans the comma-separated list left to right and stops at the first empty, malformed,
    non-existent, or mixed (index vs. UUID) entry, keeping everything before it: on a one-GPU
    host, ``"1,0"`` exposes nothing, ``"0,7"`` exposes GPU 0, and ``"2,<uuid>"`` exposes only
    GPU 2. Naming the same GPU twice hides all GPUs. Valid entries are decimal indices, ``GPU-``
    UUIDs (or unique prefixes), and ``MIG-`` instance IDs (kept unchecked as UUID form).
    ``standalone_helpers/device.py`` keeps a syntax-only copy for tool workers.

    Args:
        raw (str | None): Value of ``CUDA_VISIBLE_DEVICES``, or None if unset.
        gpus (list[tuple[int, str]] | None): Physical ``(index, uuid)`` inventory to validate
            against; if None, only syntax is checked.

    Returns:
        list[str] | None: None when ``raw`` is None (all GPUs visible in nvidia-smi order);
            otherwise the honoured entries (possibly empty), with UUID prefixes expanded when
            ``gpus`` is provided.
    """
    if raw is None:
        return None
    indices = None if gpus is None else {index for index, _ in gpus}
    honoured: list[str] = []
    for entry in (part.strip() for part in raw.split(",")):
        if not entry.isascii():  # str.isdigit accepts digits such as "²", which CUDA does not
            break
        if honoured and entry.isdigit() != honoured[0].isdigit():
            break
        if entry.isdigit():
            if indices is not None and int(entry) not in indices:
                break
            name = str(int(entry))
        elif entry.startswith("GPU-"):
            matches = [entry] if gpus is None else [uuid for _, uuid in gpus if uuid.startswith(entry)]
            if len(matches) != 1:
                break
            name = matches[0]
        elif entry.startswith("MIG-"):
            name = entry
        else:
            break
        if name in honoured:
            return []
        honoured.append(name)
    return honoured


_WARNED_CUDA_VISIBLE: set[str] = set()  # values already logged as truncated, so each is logged once


def _honoured_cuda_visible_devices() -> tuple[list[str] | None, list[tuple[int, str]] | None]:
    """Return the honoured ``CUDA_VISIBLE_DEVICES`` entries and the inventory used to validate them.

    Logs a warning once per distinct raw value when CUDA would honour fewer entries than listed.

    Returns:
        tuple[list[str] | None, list[tuple[int, str]] | None]: ``(entries, inventory)``, where
            ``entries`` is None if unset (or ``[]`` with no driver) and ``inventory`` is None if
            unset or unreadable.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None, None
    gpus = _cuda_inventory()
    # The variable only narrows the GPUs the driver has, so with no driver it names none
    entries = [] if gpus is None else parse_cuda_visible_devices(raw, gpus) or []
    # No inventory, or an empty one (a cold start), leaves nothing to truncate
    if gpus and raw not in _WARNED_CUDA_VISIBLE and len(entries) < len([p for p in raw.split(",") if p.strip()]):
        _WARNED_CUDA_VISIBLE.add(raw)
        logger.warning(
            "CUDA_VISIBLE_DEVICES=%r: CUDA stops at the first empty, malformed or missing GPU and "
            "refuses a GPU named twice, so only %s are visible",
            raw,
            entries,
        )
    return entries, gpus


def cuda_physical_indices() -> list[int | None]:
    """Return the physical nvidia-smi index for each visible GPU (``cuda:0``, ``cuda:1``, ...).

    ``cuda:N`` strings always use logical (visible) indices, whereas ``nvidia-smi`` and a pinned
    worker's ``CUDA_VISIBLE_DEVICES`` use physical indices. Workers run with
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` so CUDA ordering matches ``nvidia-smi``.

    Returns:
        list[int | None]: Physical index per visible GPU (None for MIG instances, which have no
            single GPU index), or an empty list if no NVIDIA GPU is visible.
    """
    entries, gpus = _honoured_cuda_visible_devices()
    if entries is None:
        return [index for index, _ in _cuda_inventory() or []]
    by_uuid = {uuid: index for index, uuid in gpus or []}
    return [int(entry) if entry.isdigit() else by_uuid.get(entry) for entry in entries]


def nvidia_smi_present() -> bool:
    """Return True if the ``nvidia-smi`` binary exists on PATH.

    Distinguishes a real CPU host (binary absent → 0 GPUs is the correct answer)
    from a GPU host where nvidia-smi only transiently reported no GPUs (a
    cold-start race), so callers retry detection only on the latter.
    """
    return shutil.which("nvidia-smi") is not None


def get_gpu_memory_used_physical(physical_device_id: int) -> int:
    """Get GPU memory used in bytes via nvidia-smi using physical device ID.

    Use the 0-indexed physical GPU IDs reported by nvidia-smi. These IDs are
    unaffected by ``CUDA_VISIBLE_DEVICES``. For example, with
    ``CUDA_VISIBLE_DEVICES="3,5,7"``, physical device 3 still refers to hardware
    GPU 3, even though CUDA exposes it as logical ``cuda:0``.

    For logical device ID handling (e.g., "cuda:0"), use the DeviceManager wrapper
    method get_gpu_memory_used() which handles the mapping.

    Args:
        physical_device_id (int): Physical GPU index (0-based hardware index)

    Returns:
        int: Memory used in bytes, or 0 if query fails

    Example:
        >>> # Direct physical GPU query
        >>> mem = get_gpu_memory_used_physical(3)  # Queries actual hardware GPU 3
        >>> print(f"Physical GPU 3 using {mem / 1e9:.2f} GB")
        Physical GPU 3 using 1.23 GB

    Note:
        - Queries memory.used from nvidia-smi (memory allocated by active contexts)
        - On a unified-memory GPU (GB10, DGX Spark) nvidia-smi prints ``[N/A]`` for memory.used
          and still exits 0; the sum of that GPU's compute processes' memory is used instead
        - Returns bytes for consistency with torch.cuda.memory_allocated()
        - Works across nvidia-smi versions using standard --query-gpu interface
    """
    gpu = f"--id={physical_device_id}"
    out = _run_nvidia_smi_query(gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits")
    if out is None:
        return 0
    try:
        # nvidia-smi returns memory in MiB, convert to bytes
        return int(out.strip()) * 1024 * 1024
    except ValueError:
        pass
    processes = _run_nvidia_smi_query(gpu, "--query-compute-apps=used_memory", "--format=csv,noheader,nounits")
    try:
        return sum(int(mib) for mib in (processes or "").split()) * 1024 * 1024
    except ValueError:
        return 0


def _parse_count_suffix(device: str, prefix: str) -> int:
    """Extract and validate a positive integer count after *prefix*.

    *prefix* must include the separator character (e.g. ``"cudax"``),
    so the remainder is purely numeric.

    Args:
        device (str): Full device string (e.g., ``"cudax2"``).
        prefix (str): Prefix including separator (e.g., ``"cudax"``).

    Raises:
        ValueError: If the suffix is missing, non-numeric, zero, or negative.
    """
    suffix = device[len(prefix) :]
    if not suffix:
        raise ValueError(f"Invalid device string: '{device}' (missing count)")
    try:
        num = int(suffix)
    except ValueError:
        raise ValueError(f"Invalid device string: '{device}' (count must be integer)") from None
    if num < 1:
        raise ValueError(f"Invalid count in '{device}': must be >= 1")
    return num


def _validate_index(idx_str: str, device: str) -> int:
    """Parse a device index, rejecting empty, non-integer, or negative values.

    Negatives are rejected because they would otherwise wrap to the last GPU via list indexing.
    """
    if not idx_str:
        raise ValueError(f"Invalid device: '{device}' (missing index)")
    try:
        idx = int(idx_str)
    except ValueError:
        raise ValueError(f"Invalid device: '{device}' (index must be integer)") from None
    if idx < 0:
        raise ValueError(f"Invalid device: '{device}' (index must be non-negative, got {idx})")
    return idx


# Remote dispatch targets (local device strings are validated by parse_device_string).
RemoteDevice = Literal["modal"]

# Derived, so the type and the runtime set cannot drift apart.
_REMOTE_DEVICES: frozenset[str] = frozenset(get_args(RemoteDevice))


def is_remote_device(device: str) -> TypeGuard[RemoteDevice]:
    """Return whether ``device`` dispatches elsewhere rather than running locally.

    Narrows to :data:`RemoteDevice`, so a caller inside the guard may pass ``device`` where a
    remote device is required without asserting the type by hand. The comparison is exact for
    that reason: accepting ``" modal"`` would narrow a value that no later comparison against
    ``"modal"`` will match. Normalize before calling.

    Args:
        device (str): Device string to classify, already stripped.

    Returns:
        TypeGuard[RemoteDevice]: True when ``device`` names a remote endpoint.
    """
    return device in _REMOTE_DEVICES


# Prefixes that share the GPU grammar: an accelerator kind, or "gpu" (any kind, resolved later).
_DEVICE_PREFIXES: tuple[str, ...] = (*ACCELERATOR_KINDS, "gpu")


def is_accelerator(device: str) -> bool:
    """Return True if ``device`` names a concrete accelerator kind (``cuda...`` or ``mps...``).

    Args:
        device (str): Device string to test; an unresolved ``"gpu"`` returns False.

    Returns:
        bool: True for a concrete accelerator device string.
    """
    try:
        return parse_device_string(device).kind in ACCELERATOR_KINDS
    except ValueError:
        return False


def parse_device_string(device: str) -> DeviceSpec:
    """Parse a device string into a structured :class:`DeviceSpec`.

    Accepts ``"cpu"``, ``"modal"`` (remote Modal deployment, always ``count=1``), and accelerator
    strings using any prefix in ``("cuda", "mps", "gpu")`` with grammar ``X``, ``XxN``, ``X:N``,
    ``X:0,1``, or ``X:0,X:1``. Each string may use only one prefix and must not repeat an index.

    Args:
        device (str): Device string to parse.

    Returns:
        DeviceSpec: Parsed device specification.

    Examples:
        >>> parse_device_string("cpu")
        DeviceSpec(kind='cpu', devices=['cpu'], count=1)
        >>> parse_device_string("modal")
        DeviceSpec(kind='modal', devices=['modal'], count=1)
        >>> parse_device_string("cuda")
        DeviceSpec(kind='cuda', devices=None, count=1)
        >>> parse_device_string("gpux2")
        DeviceSpec(kind='gpu', devices=None, count=2)
        >>> parse_device_string("cuda:0")
        DeviceSpec(kind='cuda', devices=['cuda:0'], count=1)
        >>> parse_device_string("mps:0")
        DeviceSpec(kind='mps', devices=['mps:0'], count=1)
        >>> parse_device_string("gpu:0,1")
        DeviceSpec(kind='gpu', devices=['gpu:0', 'gpu:1'], count=2)

    Raises:
        ValueError: If the device string format is invalid.
    """
    device = device.strip()

    if device == "cpu":
        return DeviceSpec(kind="cpu", devices=["cpu"], count=1)

    # Remote devices. Dispatch is delegated before pool partitioning, so the
    # count is nominal: the remote side decides its own physical hardware.
    if device in _REMOTE_DEVICES:
        return DeviceSpec(kind=device, devices=[device], count=1)

    kind = next((p for p in _DEVICE_PREFIXES if device == p or device.startswith((f"{p}x", f"{p}:"))), None)
    if kind is None:
        if (first := device.split(",")[0].strip()).isdigit():
            raise ValueError(f"Invalid device string '{device}': shorthand '{first}' without prefix")
        raise ValueError(f"Invalid device: '{device}'")
    if device == kind:
        return DeviceSpec(kind=kind, devices=None, count=1)
    if device.startswith(f"{kind}x"):
        return DeviceSpec(kind=kind, devices=None, count=_parse_count_suffix(device, f"{kind}x"))

    # Explicit device(s): "X:0", "X:0,1" or "X:0,X:1"
    devices: list[str] = []
    for part in (p.strip() for p in device.split(",")):
        prefix, colon, index = part.rpartition(":")
        if colon and prefix != kind:
            raise ValueError(f"Invalid device: '{device}' (one string names one GPU kind)")
        name = f"{kind}:{_validate_index(index, device)}"
        if name in devices:
            raise ValueError(f"Invalid device: '{device}' (names {name} twice)")
        devices.append(name)
    return DeviceSpec(kind=kind, devices=devices, count=len(devices))


_GPU_DETECT_RETRIES = 5
_GPU_DETECT_INTERVAL_S = 0.5


def wait_for_visible_gpus(kind: str) -> list[GPUDevice]:
    """Return visible GPUs of ``kind``, retrying briefly if its driver is present but shows none.

    Freshly started GPU containers can transiently report zero GPUs. Returns immediately when the
    driver is absent, the kind is hidden, or ``CUDA_VISIBLE_DEVICES`` syntactically hides all GPUs
    (e.g., ``""``, ``"x,0"``, ``"1,1"``).

    Args:
        kind (str): Accelerator kind.

    Returns:
        list[GPUDevice]: Visible devices of ``kind``.
    """
    gpus = visible_gpus(kind)
    if gpus or not gpu_detection_may_recover(kind):
        return gpus
    for _ in range(_GPU_DETECT_RETRIES):
        time.sleep(_GPU_DETECT_INTERVAL_S)
        forget_libcuda_inventory()
        gpus = visible_gpus(kind)
        if gpus:
            break
    return gpus


def gpu_detection_may_recover(kind: str) -> bool:
    """Return True if an empty probe for ``kind`` could succeed on retry (e.g., container cold start).

    Returns False when ``kind`` is hidden, lacks a driver, or has ``CUDA_VISIBLE_DEVICES`` set to
    a value that syntactically hides all GPUs.

    Args:
        kind (str): Accelerator kind.

    Returns:
        bool: True if re-polling may find a device of ``kind``.
    """
    if kind in hidden_accelerators():
        return False
    if kind == "cuda" and parse_cuda_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES")) == []:
        return False
    return accelerator_probe(kind).driver_present()


def device_shortfall(device: str, available: int) -> str | None:
    """Return why ``available`` visible devices cannot satisfy ``device``, or None if they can.

    Args:
        device (str): Accelerator or ``"gpu"`` device string.
        available (int): Number of visible devices of the target kind.

    Returns:
        str | None: Human-readable reason, or None if ``available`` is sufficient.
    """
    spec = parse_device_string(device)
    if available == 0:
        return f"device={device!r} needs a GPU, but none is visible"
    if spec.devices is None:
        if spec.count > available:
            return f"device={device!r} asks for {spec.count} GPUs, but only {available} are visible"
        return None
    top = max(int(entry.rpartition(":")[2]) for entry in spec.devices)
    return f"device={device!r} names GPU {top}, but only {available} are visible" if top >= available else None


def with_kind(device: str, kind: str) -> str:
    """Rewrite a ``"gpu"`` device string to a concrete ``kind`` (e.g., ``gpux2`` -> ``mpsx2``).

    Args:
        device (str): Generic ``"gpu"`` device string.
        kind (str): Concrete accelerator kind.

    Returns:
        str: Rewritten device string for ``kind``.
    """
    spec = parse_device_string(device)
    if spec.devices is None:
        return kind if spec.count == 1 else f"{kind}x{spec.count}"
    return ",".join(f"{kind}:{entry.rpartition(':')[2]}" for entry in spec.devices)


def visibility_note(kinds: Sequence[str]) -> str:
    """Format active visibility environment variables for ``kinds`` for use in error messages.

    Args:
        kinds (Sequence[str]): Accelerator kinds that were checked.

    Returns:
        str: Semicolon-separated summary (e.g., ``"CUDA_VISIBLE_DEVICES=(unset)"``).
    """
    notes = []
    if "cuda" in kinds:
        notes.append(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
    if hidden := os.environ.get(HIDDEN_ACCELERATORS_ENV_VAR):
        notes.append(f"{HIDDEN_ACCELERATORS_ENV_VAR}={hidden}")
    return "; ".join(notes)


def resolve_device(device: str, *, kinds: Sequence[str]) -> str:
    """Resolve a generic ``"gpu"`` request against available ``kinds``, passing other devices through.

    Picks the first kind in :data:`ACCELERATOR_KINDS` order that is allowed by ``kinds`` and has a
    visible device, rewriting ``gpu``/``gpuxN``/``gpu:N`` to that kind and validating requested
    logical indices against its visible count. Never falls back to ``"cpu"``; tool configs use
    ``BaseConfig.resolve_execution`` instead to handle backend selection and CPU fallback.

    Args:
        device (str): Device string (e.g., ``"gpu"``, ``"gpu:1"``, ``"cuda:0"``, or ``"cpu"``).
        kinds (Sequence[str]): Accelerator kinds the caller supports (e.g., ``("cuda",)``).

    Returns:
        str: Concrete device string.

    Raises:
        ValueError: If no allowed kind has a visible device, or the request exceeds visible count.

    Examples:
        >>> resolve_device("gpu:0,1", kinds=("cuda",))  # two or more visible GPUs
        'cuda:0,cuda:1'
        >>> resolve_device("gpu", kinds=ACCELERATOR_KINDS)  # an Apple silicon Mac
        'mps'
    """
    device = device.strip()
    if parse_device_string(device).kind != "gpu":
        return device
    usable = [kind for kind in ACCELERATOR_KINDS if kind in kinds]
    for kind in usable:
        if gpus := wait_for_visible_gpus(kind):
            if (shortfall := device_shortfall(device, len(gpus))) is not None:
                raise ValueError(f"{shortfall} on {kind}")
            return with_kind(device, kind)
    raise ValueError(
        f"device={device!r} needs a GPU, but none is visible (checked {', '.join(usable) or 'no kind'}; "
        f"{visibility_note(usable) or 'no visibility setting'}). Set device='cpu' to run here, or "
        "device='modal' to run on your Modal deployment."
    )


def _get_parent_device_list() -> list[str] | None:
    """Return the parent's honoured ``CUDA_VISIBLE_DEVICES`` entries, or None when it is unset.

    An empty list means the parent sees no GPU. Entries are physical indices or full UUIDs.
    """
    entries, _ = _honoured_cuda_visible_devices()
    return entries


def _validate_and_map_cuda_indices(
    cuda_indices: list[int],
    parent_device_list: list[str] | None,
) -> list[str]:
    """Validate CUDA indices against available GPUs and map to physical indices.

    Args:
        cuda_indices (list[int]): Logical CUDA device indices to validate.
        parent_device_list (list[str] | None): Parsed CUDA_VISIBLE_DEVICES, or None.

    Returns:
        list[str]: Physical device index strings, deduplicated and in input order.

    Raises:
        ValueError: If no GPUs available or an index exceeds visible GPUs.
    """
    if not cuda_indices:
        return []

    if min(cuda_indices) < 0:
        raise ValueError(f"CUDA indices must be non-negative; got {cuda_indices}")

    # Count GPUs from the parent CUDA_VISIBLE_DEVICES when set, else query the visible GPUs
    num_gpus = len(parent_device_list) if parent_device_list is not None else len(visible_gpus("cuda"))
    max_idx = max(cuda_indices)

    # Name CUDA_VISIBLE_DEVICES in errors, since it often explains a missing or out-of-range GPU
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
    if num_gpus == 0:
        raise ValueError(
            f"Requested CUDA indices {cuda_indices} but no GPUs detected (CUDA_VISIBLE_DEVICES={cvd}; check nvidia-smi)"
        )
    if max_idx >= num_gpus:
        if parent_device_list is not None:
            raise ValueError(
                f"CUDA index {max_idx} out of range for parent CUDA_VISIBLE_DEVICES={cvd} "
                f"(length {len(parent_device_list)}; requested {cuda_indices})"
            )
        raise ValueError(
            f"CUDA index {max_idx} out of range; only {num_gpus} GPU(s) available "
            f"(CUDA_VISIBLE_DEVICES={cvd}; requested {cuda_indices})"
        )

    # Map logical indices to physical ones through the parent list, dropping duplicates
    seen: set[str] = set()
    physical: list[str] = []
    for idx in cuda_indices:
        mapped = parent_device_list[idx] if parent_device_list is not None else str(idx)
        if mapped not in seen:
            seen.add(mapped)
            physical.append(mapped)
    return physical


def parse_device_count_requirement(spec: str) -> dict[str, int | None]:
    """Parse device count requirement into min/max range.

    Args:
        spec (str): Device count specification string

    Returns:
        dict[str, int | None]: Dict with "min" and "max" keys (None means unbounded)

    Examples:
        >>> parse_device_count_requirement("1")
        {"min": 1, "max": 1}
        >>> parse_device_count_requirement("1-2")
        {"min": 1, "max": 2}
        >>> parse_device_count_requirement(">=1")
        {"min": 1, "max": None}
        >>> parse_device_count_requirement("<=2")
        {"min": None, "max": 2}
        >>> parse_device_count_requirement(">=1,<=4")
        {"min": 1, "max": 4}

    Raises:
        ValueError: If format is invalid
    """
    spec = spec.strip()

    # Check for combined spec: ">=1,<=4"
    if "," in spec:
        parts = [p.strip() for p in spec.split(",")]
        result: dict[str, int | None] = {"min": None, "max": None}

        for part in parts:
            if part.startswith(">="):
                try:
                    result["min"] = int(part[2:])
                except ValueError:
                    raise ValueError(f"Invalid device count specification: '{spec}'") from None
            elif part.startswith("<="):
                try:
                    result["max"] = int(part[2:])
                except ValueError:
                    raise ValueError(f"Invalid device count specification: '{spec}'") from None
            else:
                raise ValueError(
                    f"Invalid device count specification: '{spec}'. Combined specs must use '>=' or '<=' operators."
                )

        # Validate min <= max if both present
        if result["min"] is not None and result["max"] is not None and result["min"] > result["max"]:
            raise ValueError(
                f"Invalid device count specification: '{spec}'. "
                f"Minimum ({result['min']}) cannot exceed maximum ({result['max']})."
            )

        return result

    # Open-ended specs: ">=1", "<=2"
    if spec.startswith(">="):
        try:
            min_count = int(spec[2:])
            return {"min": min_count, "max": None}
        except ValueError:
            raise ValueError(f"Invalid device count specification: '{spec}'") from None

    if spec.startswith("<="):
        try:
            max_count = int(spec[2:])
            return {"min": None, "max": max_count}
        except ValueError:
            raise ValueError(f"Invalid device count specification: '{spec}'") from None

    # Range spec: "1-2"
    if "-" in spec:
        parts = spec.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid device count specification: '{spec}'")

        try:
            min_count = int(parts[0])
            max_count = int(parts[1])
        except ValueError:
            raise ValueError(f"Invalid device count specification: '{spec}'") from None

        if min_count > max_count:
            raise ValueError(
                f"Invalid device count specification: '{spec}'. "
                f"Minimum ({min_count}) cannot exceed maximum ({max_count})."
            )

        if min_count < 1:
            raise ValueError(f"Invalid device count specification: '{spec}'. Device count must be >= 1.")

        return {"min": min_count, "max": max_count}

    # Exact count: "1", "2"
    try:
        count = int(spec)
    except ValueError:
        raise ValueError(f"Invalid device count specification: '{spec}'") from None

    if count < 1:
        raise ValueError(f"Invalid device count specification: '{spec}'. Device count must be >= 1.")
    return {"min": count, "max": count}


def validate_device_allocation(requested_count: int, requirement: str, tool_key: str) -> None:
    """Validate requested device count against requirement.

    Args:
        requested_count (int): Number of devices being allocated
        requirement (str): Device count requirement string (e.g., "1", "1-2", ">=1")
        tool_key (str): Tool identifier for error messages

    Behavior:
        - requested < min: Raise ValueError (tool won't work)
        - requested > max: Log WARNING (wastes resources)
        - within range: No action (valid allocation)

    Examples:
        Tool requires "1", user requests 2 → WARNING (over-allocation)
        Tool requires "2", user requests 1 → ERROR (under-allocation)
        Tool requires "1-2", user requests 2 → OK

    Raises:
        ValueError: If under-allocated (requested < minimum)
    """
    range_spec = parse_device_count_requirement(requirement)
    min_required = range_spec["min"]
    max_required = range_spec["max"]

    # Check under-allocation (ERROR)
    if min_required is not None and requested_count < min_required:
        raise ValueError(
            f"Tool '{tool_key}' requires at least {min_required} device(s), "
            f"but only {requested_count} requested. "
            f"Requirement: {requirement}"
        )

    # Check over-allocation (WARNING)
    if max_required is not None and requested_count > max_required:
        logger.warning(
            "Tool '%s' requires at most %d device(s), but %d requested. This may waste GPU resources. Requirement: %s",
            tool_key,
            max_required,
            requested_count,
            requirement,
        )


# ============================================================================
# NVIDIA GPU memory (nvidia-smi)
# ============================================================================


# What nvidia-smi prints for memory.total, memory.used and memory.free on a unified-memory GPU (GB10).
_UNIFIED_MEMORY_FIELDS = ["[N/A]", "[N/A]", "[N/A]"]


def _machine_memory_bytes() -> int:
    """Return the machine's physical memory in bytes."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _cuda_memory_info() -> list[GPUMemory]:
    """Return memory info for all NVIDIA GPUs by physical index, ignoring visibility; empty on failure.

    Unified-memory GPUs (e.g., GB10) report ``[N/A]`` for all three memory fields; for those,
    total memory is host RAM and used memory is summed across compute processes. GPUs with
    otherwise unreadable memory fields are skipped.
    """
    out = _run_nvidia_smi_query(
        "--query-gpu=index,name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    )
    if out is None:
        return []

    gpus: list[GPUMemory] = []
    for line in out.strip().split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        index, name, memory = int(parts[0]), parts[1], parts[2:5]
        if memory == _UNIFIED_MEMORY_FIELDS:
            total, used = _machine_memory_bytes(), get_gpu_memory_used_physical(index)
        elif all(field.isdigit() for field in memory[:2]):
            total, used = (int(field) * 1024 * 1024 for field in memory[:2])  # MiB to bytes
        else:
            continue
        gpus.append(GPUMemory(kind="cuda", index=index, name=name, total_bytes=total, used_bytes=used))
    return gpus


def _cuda_process_memory() -> list[dict[str, int | str]]:
    """Return per-process memory across all NVIDIA GPUs by physical index; empty on failure.

    GPU index is mapped from PCI bus ID, falling back to ``-1`` if the mapping fails.
    """
    out = _run_nvidia_smi_query(
        "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    )
    if out is None:
        return []

    try:
        # Build PCI bus ID to GPU index mapping
        bus_to_index = _get_pci_bus_to_index_mapping()

        processes: list[dict[str, int | str]] = []
        for line in out.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpu_bus_id = parts[0]
                gpu_index = bus_to_index.get(gpu_bus_id, -1)

                processes.append(
                    {
                        "gpu_index": gpu_index,
                        "pid": int(parts[1]),
                        "process_name": parts[2],
                        "used_bytes": int(parts[3]) * 1024 * 1024,  # MiB to bytes
                    }
                )
        return processes
    except ValueError:
        return []


def _get_pci_bus_to_index_mapping() -> dict[str, int]:
    """Build a mapping from PCI bus ID to GPU index.

    Returns:
        dict[str, int]: Dict mapping PCI bus ID (str) to GPU index (int).
            Empty dict if query fails.
    """
    out = _run_nvidia_smi_query(
        "--query-gpu=index,pci.bus_id",
        "--format=csv,noheader,nounits",
    )
    if out is None:
        return {}

    try:
        mapping = {}
        for line in out.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                mapping[parts[1]] = int(parts[0])
        return mapping
    except ValueError:
        return {}


# ============================================================================
# The Apple GPU (sysctl, ioreg)
# ============================================================================


@functools.cache
def _mps_inventory() -> int:
    """Return the Apple GPU count: 1 on Apple silicon with an AGXAccelerator, otherwise 0.

    macOS VMs run Darwin/arm64 without an AGXAccelerator, so MPS is unavailable there. Cached
    because GPU hardware does not change while the process runs.
    """
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return 0
    return 1 if _agx_stats() is not None else 0


def _run_text(*args: str) -> str | None:
    """Run a macOS query command (``sysctl`` or ``ioreg``) and return stdout, or None on failure."""
    try:
        result = subprocess.run(list(args), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def _ioreg_value(text: str, key: str) -> str | None:
    """Extract the unquoted value of ``"key"=...`` from ``ioreg`` output."""
    match = re.search(rf'"{re.escape(key)}"\s*=\s*("([^"]*)"|\d+)', text)
    if match is None:
        return None
    return match.group(2) if match.group(2) is not None else match.group(1)


def _agx_stats() -> str | None:
    """Return the ``AGXAccelerator`` ioreg entry, or None if absent or unreadable.

    ``ioreg`` exits 0 with empty output when no ``AGXAccelerator`` exists.
    """
    stats = _run_text("ioreg", "-r", "-d", "1", "-c", "AGXAccelerator")
    return stats if stats and stats.strip() else None


def _mps_used_bytes(stats: str | None) -> int:
    """Extract ``"In use system memory"`` from ``AGXAccelerator`` ioreg output, or 0 if absent."""
    used = None if stats is None else _ioreg_value(stats, "In use system memory")
    return int(used) if used is not None else 0


def _mps_memory_info() -> list[GPUMemory]:
    """Return Apple GPU memory for display (total host RAM via ``hw.memsize`` and GPU-used bytes).

    Returns an empty list off Apple silicon.
    """
    if not _mps_inventory():
        return []
    stats = _agx_stats()
    memsize = _run_text("sysctl", "-n", "hw.memsize")
    if stats is None or memsize is None:
        return []
    try:
        total = int(memsize.strip())
    except ValueError:
        return []
    name = _ioreg_value(stats, "model") or "Apple GPU"
    return [GPUMemory(kind="mps", index=0, name=name, total_bytes=total, used_bytes=_mps_used_bytes(stats))]


# ============================================================================
# One probe per accelerator kind
# ============================================================================


class AcceleratorProbe(Protocol):
    """Uniform interface implemented by each accelerator kind so callers stay kind-agnostic.

    Functional methods (``visible``, ``memory_used``, ``pin_env``) operate on logical (visible)
    indices. Display methods (``memory_info``, ``process_memory``) report machine-wide physical
    devices and ignore visibility filters so output matches nvidia-smi and Activity Monitor.
    """

    kind: str

    def visible(self) -> list[str]:
        """Return logical device IDs visible to this process (e.g., ``["cuda:0", "cuda:1"]``)."""
        ...

    def driver_present(self) -> bool:
        """Return True if this kind's driver is installed, even if no device is currently visible."""
        ...

    def exclusive_mode(self) -> bool:
        """Return True if any device of this kind allows only one process at a time."""
        ...

    def memory_info(self) -> list[GPUMemory]:
        """Return machine-wide memory info for each device of this kind, for display."""
        ...

    def memory_used(self, index: int) -> int:
        """Return total memory in bytes used across all processes on visible device ``index`` (0 on failure)."""
        ...

    def process_memory(self) -> list[dict[str, int | str]]:
        """Return per-process memory usage on devices of this kind, for display."""
        ...

    def pin_env(self, indices: Sequence[int]) -> dict[str, str]:
        """Return env vars that pin a worker to visible device ``indices``."""
        ...

    def hide_env(self) -> dict[str, str]:
        """Return env vars that hide this accelerator kind from a CPU-pinned worker."""
        ...


class _CudaProbe:
    """Probe for NVIDIA GPUs via nvidia-smi or the CUDA driver, respecting ``CUDA_VISIBLE_DEVICES``."""

    kind = "cuda"

    def visible(self) -> list[str]:
        if self.kind in hidden_accelerators():
            return []
        return [f"cuda:{index}" for index in range(len(cuda_physical_indices()))]

    def driver_present(self) -> bool:
        return nvidia_smi_present()

    def exclusive_mode(self) -> bool:
        return is_exclusive_process_mode()

    def memory_info(self) -> list[GPUMemory]:
        return _cuda_memory_info()

    def memory_used(self, index: int) -> int:
        if self.kind in hidden_accelerators():
            return 0
        physical = cuda_physical_indices()
        physical_index = physical[index] if 0 <= index < len(physical) else None
        return 0 if physical_index is None else get_gpu_memory_used_physical(physical_index)

    def process_memory(self) -> list[dict[str, int | str]]:
        return _cuda_process_memory()

    def pin_env(self, indices: Sequence[int]) -> dict[str, str]:
        physical = _validate_and_map_cuda_indices(list(indices), _get_parent_device_list())
        return {"CUDA_VISIBLE_DEVICES": ",".join(physical), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}

    def hide_env(self) -> dict[str, str]:
        return {"CUDA_VISIBLE_DEVICES": ""}


class _MpsProbe:
    """Probe for the Apple silicon GPU (no per-process memory breakdown or exclusive mode on macOS)."""

    kind = "mps"

    def visible(self) -> list[str]:
        if self.kind in hidden_accelerators():
            return []
        return [f"mps:{index}" for index in range(_mps_inventory())]

    def driver_present(self) -> bool:
        return _mps_inventory() > 0

    def exclusive_mode(self) -> bool:
        return False

    def memory_info(self) -> list[GPUMemory]:
        return _mps_memory_info()

    def memory_used(self, index: int) -> int:
        return _mps_used_bytes(_agx_stats()) if 0 <= index < len(self.visible()) else 0

    def process_memory(self) -> list[dict[str, int | str]]:
        return []

    def pin_env(self, indices: Sequence[int]) -> dict[str, str]:  # noqa: ARG002 -- the protocol's signature
        return {}

    def hide_env(self) -> dict[str, str]:
        return {HIDDEN_ACCELERATORS_ENV_VAR: ",".join(sorted(hidden_accelerators() | {self.kind}))}


_PROBES: dict[str, AcceleratorProbe] = {"cuda": _CudaProbe(), "mps": _MpsProbe()}


def accelerator_probe(kind: str) -> AcceleratorProbe:
    """Return the :class:`AcceleratorProbe` for ``kind``.

    Args:
        kind (str): Accelerator kind from :data:`ACCELERATOR_KINDS`.

    Returns:
        AcceleratorProbe: Probe for ``kind``.

    Raises:
        ValueError: If ``kind`` is not a recognized accelerator kind.
    """
    if kind not in _PROBES:
        raise ValueError(f"Unknown accelerator kind {kind!r}; expected one of {list(ACCELERATOR_KINDS)}")
    return _PROBES[kind]


def visible_gpus(kind: str | None = None) -> list[GPUDevice]:
    """Return all visible accelerators, ordered by :data:`ACCELERATOR_KINDS` then logical index.

    Respects ``CUDA_VISIBLE_DEVICES`` and ``PROTO_HIDDEN_ACCELERATORS``.

    Args:
        kind (str | None): Specific accelerator kind to query, or None for all kinds.

    Returns:
        list[GPUDevice]: Visible devices.

    Example:
        >>> [str(gpu) for gpu in visible_gpus()]  # an Apple silicon Mac
        ['mps:0']
    """
    kinds = ACCELERATOR_KINDS if kind is None else (kind,)
    return [
        GPUDevice(name, int(device.rpartition(":")[2]))
        for name in kinds
        for device in accelerator_probe(name).visible()
    ]


def get_gpu_memory_info(kind: str | None = None) -> list[GPUMemory]:
    """Return machine-wide memory info for all accelerators, for display only.

    Uses physical indices (matching nvidia-smi for CUDA) and ignores ``CUDA_VISIBLE_DEVICES`` and
    ``PROTO_HIDDEN_ACCELERATORS``. Device allocation never reads this helper.

    Args:
        kind (str | None): Specific accelerator kind, or None for all kinds.

    Returns:
        list[GPUMemory]: One entry per device, or an empty list if none can be read.

    Example:
        >>> for gpu in get_gpu_memory_info():
        ...     print(f"{gpu.kind}:{gpu.index}: {gpu.used_bytes / 1e9:.1f} / {gpu.total_bytes / 1e9:.1f} GB")
        cuda:0: 1.2 / 80.0 GB
    """
    kinds = ACCELERATOR_KINDS if kind is None else (kind,)
    return [gpu for name in kinds for gpu in accelerator_probe(name).memory_info()]


def get_gpu_process_memory(kind: str | None = None) -> list[dict[str, int | str]]:
    """Return per-process GPU memory across the machine, for display only.

    Reported only for NVIDIA GPUs (by physical nvidia-smi index, ignoring
    ``CUDA_VISIBLE_DEVICES``); macOS does not expose per-process GPU memory.

    Args:
        kind (str | None): Specific accelerator kind, or None for all kinds.

    Returns:
        list[dict[str, int | str]]: Dicts with ``gpu_index`` (physical, or ``-1`` if unknown),
            ``pid``, ``process_name``, and ``used_bytes``.

    Example:
        >>> for proc in get_gpu_process_memory():
        ...     print(f"PID {proc['pid']}: {proc['used_bytes'] / 1e9:.1f} GB on GPU {proc['gpu_index']}")
        PID 12345: 2.3 GB on GPU 0
    """
    kinds = ACCELERATOR_KINDS if kind is None else (kind,)
    return [proc for name in kinds for proc in accelerator_probe(name).process_memory()]


def display_gpu_memory_usage(
    bar_width: int = 40,
    name_width: int = 30,
    show_processes: bool = False,
    verbose: bool = False,
    devices: list[str] | None = None,
) -> None:
    """Print accelerator memory usage as a horizontal bar chart.

    Shows all accelerators on the machine by physical index (ignoring ``CUDA_VISIBLE_DEVICES`` and
    ``PROTO_HIDDEN_ACCELERATORS``) so output matches nvidia-smi and Activity Monitor. Prints
    nothing if no accelerator can be queried.

    Args:
        bar_width (int): Width of the progress bar in characters (default: 40).
        name_width (int): Maximum width for the device name before truncation (default: 30).
        show_processes (bool): Show per-process usage on NVIDIA GPUs (default: False).
        verbose (bool): If True, print full details (device name, utilization); if False, print a
            compact one-line-per-device summary (default: False).
        devices (list[str] | None): Physical device IDs to include (e.g., ``["cuda:0", "mps:0"]``),
            or None for all devices.

    Example output (verbose=True, show_processes=True):
        cuda:0 | NVIDIA H100 80GB HBM3      | [████░░░░░░░░░░░░░░░░░░░░] | 12.5 / 80.0 GB (15.6%)
          → PID 12345 (python): 10.2 GB

    Example output (verbose=False):
        cuda:0: 12.5 / 80.0 GB  ████░░░░░░░░░░
        mps:0:   4.1 / 68.7 GB  █░░░░░░░░░░░░░
    """
    gpu_info = get_gpu_memory_info()
    if devices is not None:
        gpu_info = [gpu for gpu in gpu_info if f"{gpu.kind}:{gpu.index}" in set(devices)]
    if not gpu_info:
        return

    if not verbose:
        compact_bar_width = 14
        for gpu in gpu_info:
            total_gb, used_gb = gpu.total_bytes / 1e9, gpu.used_bytes / 1e9
            filled = max(
                0, min(int((used_gb / total_gb) * compact_bar_width) if total_gb > 0 else 0, compact_bar_width)
            )
            bar = "█" * filled + "░" * (compact_bar_width - filled)
            print(f"{gpu.kind}:{gpu.index}: {used_gb:5.1f} / {total_gb:5.1f} GB  {bar}")
        return

    processes_by_gpu: dict[int, list[dict[str, Any]]] = {}
    for proc in get_gpu_process_memory("cuda") if show_processes else []:
        processes_by_gpu.setdefault(int(proc["gpu_index"]), []).append(proc)

    for gpu in gpu_info:
        name_display = gpu.name[:name_width].ljust(name_width)
        total_gb, used_gb = gpu.total_bytes / 1e9, gpu.used_bytes / 1e9
        utilization = (gpu.used_bytes / gpu.total_bytes) * 100 if gpu.total_bytes > 0 else 0
        filled = max(0, min(int((used_gb / total_gb) * bar_width) if total_gb > 0 else 0, bar_width))
        bar = "█" * filled + "░" * (bar_width - filled)
        label = f"{gpu.kind}:{gpu.index}"
        print(f"{label:>6} | {name_display} | [{bar}] | {used_gb:5.1f} / {total_gb:5.1f} GB ({utilization:5.1f}%)")
        for proc in processes_by_gpu.get(gpu.index, []) if gpu.kind == "cuda" else []:
            proc_gb = int(proc["used_bytes"]) / 1e9
            print(f"  → PID {proc['pid']:6d} ({proc['process_name']:12s}): {proc_gb:5.1f} GB")
