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
from collections.abc import Sequence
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

# Comma-separated accelerator kinds that this process and its workers treat as absent, e.g. "mps".
HIDDEN_ACCELERATORS_ENV_VAR = "PROTO_HIDDEN_ACCELERATORS"


def hidden_accelerators() -> frozenset[str]:
    """Return the accelerator kinds ``PROTO_HIDDEN_ACCELERATORS`` hides, which report no device."""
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
    """One visible accelerator.

    Attributes:
        kind (str): Its accelerator kind, e.g. ``"cuda"`` or ``"mps"``.
        index (int): Its logical (visible) index within its kind.
    """

    kind: str
    index: int

    def __str__(self) -> str:
        """Return the device id, e.g. ``"cuda:0"``."""
        return f"{self.kind}:{self.index}"


@dataclass(frozen=True)
class GPUMemory:
    """Memory of one accelerator on this machine, for display.

    Attributes:
        kind (str): Its accelerator kind.
        index (int): Its physical index (nvidia-smi's for cuda), ignoring visibility.
        name (str): Its model name.
        total_bytes (int): Memory it can use. A unified-memory GPU (Apple silicon, NVIDIA GB10)
            shares the machine's memory, so this is the machine's memory.
        used_bytes (int): Memory in use by every process on it.
    """

    kind: str
    index: int
    name: str
    total_bytes: int
    used_bytes: int

    @property
    def free_bytes(self) -> int:
        """Return the memory not in use.

        On a unified-memory GPU this ignores the CPU's own allocations, so it reads optimistically.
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


# A CUDA context could not be acquired: cuInit failed, no device is visible, the device is busy or
# unavailable, or JAX could not initialize its CUDA backend. JAX words the cause differently across
# versions ("No visible GPU devices" in 0.5, "Backend 'cuda' is not in the list of known backends" in
# 0.9 and later), so its stable prefix is matched. The backend caches this, so the worker is retired
# (leaves_worker_unusable). Under Exclusive_Process it is usually a device-handoff race and is retried
# (tool_registry._is_transient_gpu_acquisition_error).
_GPU_ACQUISITION_ERROR_SIGNATURES = (
    "no visible gpu devices",
    "failed call to cuinit",
    "cuda-capable device(s) is/are busy or unavailable",
    "unable to initialize backend 'cuda'",
)

# Runtime faults of this family destroy the CUDA context rather than only the operation that raised:
# device-side asserts, illegal memory accesses, misaligned addresses, unspecified launch failures.
# The two backends report them differently, so both spellings are listed:
#
#   torch   RuntimeError: CUDA error: device-side assert triggered
#   JAX/XLA XlaRuntimeError: INTERNAL: ... CUDA_ERROR_ILLEGAL_ADDRESS
#
# XLA is matched by driver enum rather than by a "cuda_error_" prefix, so that CUDA_ERROR_NO_DEVICE
# (an acquisition failure) and CUDA_ERROR_OUT_OF_MEMORY are not swept in.
#
# A recoverable torch allocator error uses "CUDA out of memory" and does not match.
# A raw-runtime error may instead say "CUDA error: out of memory" and match this set.
# In that rare case the worker restarts unnecessarily, but results remain correct.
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
    """Returns the number of physical NVIDIA GPUs, regardless of ``CUDA_VISIBLE_DEVICES``.

    Counts the GPU inventory (nvidia-smi, or the CUDA driver where nvidia-smi is not installed).

    Returns:
        int: Number of physical GPUs, or 0 when none can be listed.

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
    """Drop the cached CUDA driver answer, so the next GPU count asks the driver again."""
    _LIBCUDA_INVENTORY.clear()


def _libcuda_inventory() -> list[tuple[int, str]] | None:
    """Return each NVIDIA GPU's index and UUID from the CUDA driver, ignoring ``CUDA_VISIBLE_DEVICES``.

    Used where nvidia-smi is not installed, as in a container given CUDA but not the driver tools.
    The driver is initialised in a subprocess, so this process never creates a CUDA context. The
    answer, a failure included, is kept for the process; the cold-start retry forgets it first.

    Returns:
        list[tuple[int, str]] | None: ``(index, uuid)`` per GPU, or None when the driver is absent, fails or
            lists none.
    """
    if "gpus" in _LIBCUDA_INVENTORY:
        return _LIBCUDA_INVENTORY["gpus"]
    _LIBCUDA_INVENTORY["gpus"] = _query_libcuda_inventory()
    return _LIBCUDA_INVENTORY["gpus"]


def _query_libcuda_inventory() -> list[tuple[int, str]] | None:
    """Ask the CUDA driver for its GPUs in a subprocess; None when it is absent, fails or lists none."""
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
    """Return each NVIDIA GPU's physical index and UUID, ignoring ``CUDA_VISIBLE_DEVICES``.

    Asks nvidia-smi, and the CUDA driver where nvidia-smi is not installed. macOS has no NVIDIA driver,
    so a Mac asks neither.

    Returns:
        list[tuple[int, str]] | None: ``(index, uuid)`` per GPU, or None when neither can be asked.
    """
    if platform.system() == "Darwin":
        return None
    out = _run_nvidia_smi_query("--query-gpu=index,uuid", "--format=csv,noheader")
    return _libcuda_inventory() if out is None else _parse_inventory(out)


def parse_cuda_visible_devices(raw: str | None, gpus: list[tuple[int, str]] | None = None) -> list[str] | None:
    """Return the ``CUDA_VISIBLE_DEVICES`` entries the CUDA runtime honours, in ``cuda:N`` order.

    The runtime reads the list left to right, trims each entry, and stops at the first entry that is
    empty, malformed, names no GPU, or switches between index and UUID form, keeping the entries
    before it: on a one-GPU host ``"1,0"`` shows no GPU and ``"0,7"`` shows one, and ``"2,<uuid>"``
    shows only GPU 2. A GPU named twice makes it refuse the whole list, so no GPU is visible. An entry
    is a GPU index, a ``GPU-`` UUID (or a unique prefix of one), or a ``MIG-`` instance, which is
    kept unchecked and counts as UUID form.
    ``standalone_helpers/device.py`` holds a copy for tool workers, which checks only the form.

    Args:
        raw (str | None): The variable's value, or None when it is unset.
        gpus (list[tuple[int, str]] | None): Each GPU's nvidia-smi ``(index, uuid)``, to check that
            indices and UUIDs exist; None checks only the form.

    Returns:
        list[str] | None: None when unset (every GPU, in nvidia-smi order); otherwise the honoured
            entries, possibly empty, with UUID prefixes expanded when ``gpus`` is given.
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
    """Return the honoured ``CUDA_VISIBLE_DEVICES`` entries and the inventory they were checked against.

    Logs once per value when the runtime would honour fewer entries than the variable lists.

    Returns:
        tuple[list[str] | None, list[tuple[int, str]] | None]: The entries (None when unset, empty
            when no inventory exists) and the inventory (None when unset or when no GPU can be listed).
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
    """Return the nvidia-smi index of each GPU the CUDA runtime numbers ``cuda:0``, ``cuda:1``, ...

    ``cuda:N`` strings are always these runtime (virtual) indices; nvidia-smi and the values written
    to a pinned worker's ``CUDA_VISIBLE_DEVICES`` use the physical ones. Workers run with
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, so the runtime orders GPUs as nvidia-smi does.

    Returns:
        list[int | None]: One entry per visible NVIDIA GPU; None for a MIG instance, which has no
            index. Empty when no NVIDIA GPU is visible.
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


# Device strings that dispatch the tool somewhere else instead of running it
# locally. "modal" is the caller's own Modal deployment.
#
# This is only the remote set. Local device strings ("cpu", "cuda", "cuda:0",
# "mps", "cudax4", ...) are unconstrained and validated by parse_device_string.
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
    """Return whether ``device`` names a concrete accelerator kind (``cuda...`` or ``mps...``).

    Args:
        device (str): A device string; an unresolved ``gpu`` is not a concrete kind.

    Returns:
        bool: True for an accelerator device string.
    """
    try:
        return parse_device_string(device).kind in ACCELERATOR_KINDS
    except ValueError:
        return False


def parse_device_string(device: str) -> DeviceSpec:
    """Parse a device string into a structured :class:`DeviceSpec`.

    Supports CPU, the remote device string ``"modal"`` (the caller's own Modal deployment, always
    ``count`` 1), and accelerators. Every accelerator prefix (``cuda``, ``mps``, or ``gpu`` for any
    kind, see :func:`resolve_device`) shares one grammar: ``X``, ``XxN``, ``X:N``, and ``X:0,1`` or
    ``X:0,X:1``. One string names one prefix, and an index may appear only once.

    Args:
        device (str): Device string to parse.

    Returns:
        DeviceSpec: class:`DeviceSpec` describing the parsed device.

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
        ValueError: If device string format is invalid.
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
    """Return :func:`visible_gpus` of ``kind``, re-polling briefly when its driver is present but shows none.

    A freshly scheduled GPU container can report no GPU for a moment. A kind with no driver, a
    hidden kind, or a ``CUDA_VISIBLE_DEVICES`` that hides every GPU by its form (``""``, ``"x,0"``,
    ``"1,1"``) answers at once.

    Args:
        kind (str): An accelerator kind.

    Returns:
        list[GPUDevice]: The visible devices of ``kind``.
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
    """Whether a kind showing no device could still show one when polled again, as on a GPU container's cold start.

    Not when the kind is hidden, when ``CUDA_VISIBLE_DEVICES`` hides every GPU by its form (``""``,
    ``"x,0"``, ``"1,1"``), or when the kind has no driver here.

    Args:
        kind (str): An accelerator kind.

    Returns:
        bool: True when a re-poll could find a device of ``kind``.
    """
    if kind in hidden_accelerators():
        return False
    if kind == "cuda" and parse_cuda_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES")) == []:
        return False
    return accelerator_probe(kind).driver_present()


def device_shortfall(device: str, available: int) -> str | None:
    """Return why ``available`` visible devices of one kind cannot serve ``device``, or None.

    Args:
        device (str): An accelerator or ``gpu`` device string.
        available (int): How many devices of the kind it will run on are visible.

    Returns:
        str | None: The reason, e.g. ``"device='gpu:2' names GPU 2, but only 2 are visible"``.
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
    """Return a ``gpu`` device string rewritten to ``kind``: ``gpux2`` becomes ``mpsx2``, ``gpu:1`` ``cuda:1``.

    Args:
        device (str): A ``gpu`` device string.
        kind (str): The accelerator kind to name.

    Returns:
        str: The same request on ``kind``.
    """
    spec = parse_device_string(device)
    if spec.devices is None:
        return kind if spec.count == 1 else f"{kind}x{spec.count}"
    return ",".join(f"{kind}:{entry.rpartition(':')[2]}" for entry in spec.devices)


def visibility_note(kinds: Sequence[str]) -> str:
    """Return the settings that decide which devices of ``kinds`` are visible, for an error message.

    Args:
        kinds (Sequence[str]): The accelerator kinds that were checked.

    Returns:
        str: E.g. ``"CUDA_VISIBLE_DEVICES=(unset); PROTO_HIDDEN_ACCELERATORS=mps"``.
    """
    notes = []
    if "cuda" in kinds:
        notes.append(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
    if hidden := os.environ.get(HIDDEN_ACCELERATORS_ENV_VAR):
        notes.append(f"{HIDDEN_ACCELERATORS_ENV_VAR}={hidden}")
    return "; ".join(notes)


def resolve_device(device: str, *, kinds: Sequence[str]) -> str:
    """Resolve a ``gpu`` request to this machine's accelerators of ``kinds``, passing every other device through.

    The first kind of ``kinds``, in :data:`ACCELERATOR_KINDS` order, with a visible device is used:
    ``gpu`` and ``gpuxN`` become ``cuda`` and ``cudaxN``, and ``gpu:N`` becomes ``cuda:N``. The
    indices are virtual (``cuda:N`` is the N-th GPU ``CUDA_VISIBLE_DEVICES`` leaves visible) and are
    checked against that kind's visible count. ``gpu`` never resolves to ``cpu``. A config resolves
    its device with ``BaseConfig.resolve_execution`` instead, which also picks the backend.

    Args:
        device (str): Device string, e.g. ``"gpu"``, ``"gpu:1"``, ``"cuda:0"`` or ``"cpu"``.
        kinds (Sequence[str]): The accelerator kinds the caller can use, e.g. ``("cuda",)``.

    Returns:
        str: The concrete device to run on.

    Raises:
        ValueError: If no device of ``kinds`` is visible, or ``gpu:N`` or ``gpuxN`` asks for more
            than the chosen kind has.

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
    """Return every NVIDIA GPU's memory by its nvidia-smi index, ignoring visibility; empty on failure.

    A unified-memory GPU (GB10) reports ``[N/A]`` for all three memory fields. Like the Apple GPU, its
    total is the machine's memory and its use is that of its processes. A GPU whose fields are unreadable
    for any other reason is left out, never given the machine's memory.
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
    """Return each process's memory on every NVIDIA GPU, by nvidia-smi index; empty on failure.

    The GPU index is inferred from the PCI bus ID, and is -1 when that mapping fails.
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
    """Return how many Apple GPUs this machine has: one on Apple silicon with an AGXAccelerator, else none.

    A macOS VM is Darwin/arm64 without one, and MPS is unavailable there. Cached, since the hardware
    cannot change while the process runs.
    """
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return 0
    return 1 if _agx_stats() is not None else 0


def _run_text(*args: str) -> str | None:
    """Run a macOS query command (``sysctl``, ``ioreg``), returning stdout or None on failure."""
    try:
        result = subprocess.run(list(args), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def _ioreg_value(text: str, key: str) -> str | None:
    """Return the value of ``"key"=value`` or ``"key" = "value"`` in ioreg output, unquoted."""
    match = re.search(rf'"{re.escape(key)}"\s*=\s*("([^"]*)"|\d+)', text)
    if match is None:
        return None
    return match.group(2) if match.group(2) is not None else match.group(1)


def _agx_stats() -> str | None:
    """Return the Apple GPU's ioreg entry (AGXAccelerator), or None when there is none or it cannot be read.

    ioreg exits 0 with no output when no AGXAccelerator exists.
    """
    stats = _run_text("ioreg", "-r", "-d", "1", "-c", "AGXAccelerator")
    return stats if stats and stats.strip() else None


def _mps_used_bytes(stats: str | None) -> int:
    """Return the AGXAccelerator's ``"In use system memory"`` from its ioreg entry, 0 when absent."""
    used = None if stats is None else _ioreg_value(stats, "In use system memory")
    return int(used) if used is not None else 0


def _mps_memory_info() -> list[GPUMemory]:
    """Return the Apple GPU's memory, for display: the machine's memory, and what the GPU driver has in use.

    The GPU shares the machine's memory, so its total is ``hw.memsize``. Empty off Apple silicon.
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
    """What every accelerator kind reports, so callers never branch on the kind.

    Functional methods (``visible``, ``memory_used``, ``pin_env``) use visible, logical indices.
    Display methods (``memory_info``, ``process_memory``) show the whole machine by physical index
    and ignore visibility, so they can be checked against nvidia-smi or Activity Monitor.
    """

    kind: str

    def visible(self) -> list[str]:
        """Return the logical ids of this kind's visible devices, e.g. ``["cuda:0", "cuda:1"]``."""
        ...

    def driver_present(self) -> bool:
        """Return whether this kind's driver is installed, even if it shows no device yet."""
        ...

    def exclusive_mode(self) -> bool:
        """Return whether a device of this kind admits only one process at a time."""
        ...

    def memory_info(self) -> list[GPUMemory]:
        """Return each device's memory on the whole machine, for display."""
        ...

    def memory_used(self, index: int) -> int:
        """Return the memory every process uses on visible device ``index``, in bytes (0 on failure)."""
        ...

    def process_memory(self) -> list[dict[str, int | str]]:
        """Return each process's memory on this kind's devices, for display."""
        ...

    def pin_env(self, indices: Sequence[int]) -> dict[str, str]:
        """Return the environment that pins a worker to visible devices ``indices``."""
        ...

    def hide_env(self) -> dict[str, str]:
        """Return the environment that keeps a cpu-pinned worker from seeing this kind."""
        ...


class _CudaProbe:
    """NVIDIA GPUs, through nvidia-smi or the CUDA driver, numbered as ``CUDA_VISIBLE_DEVICES`` leaves them."""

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
    """The Apple GPU: one on Apple silicon. macOS reports no per-process GPU memory and no exclusive mode."""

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
    """Return the probe of accelerator ``kind``.

    Args:
        kind (str): A name from :data:`ACCELERATOR_KINDS`.

    Returns:
        AcceleratorProbe: Its probe.

    Raises:
        ValueError: If ``kind`` is not an accelerator kind.
    """
    if kind not in _PROBES:
        raise ValueError(f"Unknown accelerator kind {kind!r}; expected one of {list(ACCELERATOR_KINDS)}")
    return _PROBES[kind]


def visible_gpus(kind: str | None = None) -> list[GPUDevice]:
    """Return every visible accelerator, in :data:`ACCELERATOR_KINDS` order then each probe's order.

    Built only from the probes, so ``CUDA_VISIBLE_DEVICES`` and ``PROTO_HIDDEN_ACCELERATORS`` apply.
    Any GPU: ``bool(visible_gpus())``. One kind's count: ``len(visible_gpus("cuda"))``.

    Args:
        kind (str | None): An accelerator kind to list alone, or None for every kind.

    Returns:
        list[GPUDevice]: The visible devices.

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
    """Return the memory of every accelerator on the machine, for display only.

    Covers the whole machine by physical index (nvidia-smi's for cuda) and ignores
    ``CUDA_VISIBLE_DEVICES`` and ``PROTO_HIDDEN_ACCELERATORS``, so it matches nvidia-smi and Activity
    Monitor. Allocation never reads it.

    Args:
        kind (str | None): An accelerator kind, or None for every kind.

    Returns:
        list[GPUMemory]: One entry per device, empty when none can be read.

    Example:
        >>> for gpu in get_gpu_memory_info():
        ...     print(f"{gpu.kind}:{gpu.index}: {gpu.used_bytes / 1e9:.1f} / {gpu.total_bytes / 1e9:.1f} GB")
        cuda:0: 1.2 / 80.0 GB
    """
    kinds = ACCELERATOR_KINDS if kind is None else (kind,)
    return [gpu for name in kinds for gpu in accelerator_probe(name).memory_info()]


def get_gpu_process_memory(kind: str | None = None) -> list[dict[str, int | str]]:
    """Return each process's memory on every accelerator on the machine, for display only.

    Only NVIDIA GPUs report it, by nvidia-smi index, ignoring ``CUDA_VISIBLE_DEVICES``. macOS does
    not expose per-process GPU memory.

    Args:
        kind (str | None): An accelerator kind, or None for every kind.

    Returns:
        list[dict[str, int | str]]: Dicts with ``gpu_index`` (physical, -1 when unknown), ``pid``,
            ``process_name`` and ``used_bytes``.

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
    """Display accelerator memory usage with horizontal bar chart visualization.

    Compact, fixed-width display of memory usage with optional process details. Shows every
    accelerator on the machine by physical index (nvidia-smi's for cuda), ignoring
    ``CUDA_VISIBLE_DEVICES`` and ``PROTO_HIDDEN_ACCELERATORS``, so the display matches nvidia-smi.
    Returns without printing when no accelerator can be read.

    Args:
        bar_width (int): Width of the progress bar in characters (default: 40)
        name_width (int): Maximum width for the device name (default: 30, will be truncated)
        show_processes (bool): Show individual processes using each NVIDIA GPU (default: False)
        verbose (bool): If True, show full details (name, percentage). If False, show
            a compact one-line-per-device view. (default: False)
        devices (list[str] | None): Physical device ids to display, e.g. ``["cuda:0", "mps:0"]``
            (default: None, show all).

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
