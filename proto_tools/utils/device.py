"""Detect GPUs and resolve which devices a tool can use.

GPU detection uses nvidia-smi rather than torch.cuda so that the
orchestrator package works with a CPU-only PyTorch install (or no
PyTorch at all).  Actual GPU workloads run inside isolated venvs
that have their own CUDA-enabled PyTorch.
"""

import ctypes
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard, get_args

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


@dataclass(frozen=True)
class DeviceSpec:
    """Structured result from :func:`parse_device_string`.

    Attributes:
        kind (str): ``"cpu"``, ``"cuda"``, ``"modal"``, or ``"gpu"`` (any GPU, not yet resolved).
        devices (list[str] | None): Explicit device IDs when provided (e.g. ``["cuda:0"]``),
            ``None`` for auto-allocate GPUs.
        count (int): Number of GPUs requested (always 1 for cpu and remote devices).
    """

    kind: str
    devices: list[str] | None
    count: int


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

    Asks nvidia-smi, and the CUDA driver where nvidia-smi is not installed.

    Returns:
        list[tuple[int, str]] | None: ``(index, uuid)`` per GPU, or None when neither can be asked.
    """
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


def number_of_visible_gpus() -> int:
    """Return the number of GPUs the CUDA runtime sees after ``CUDA_VISIBLE_DEVICES``.

    Unset, every physical GPU is visible. Set, the count is the entries the runtime honours (see
    :func:`parse_cuda_visible_devices`), so ``""``, a repeated GPU or a malformed first entry give 0.
    The variable only narrows the machine's GPUs, so with none it gives 0 whatever it lists.

    Returns:
        int: Number of visible GPUs.

    Example:
        >>> number_of_visible_gpus()  # 8-GPU host, CUDA_VISIBLE_DEVICES unset
        8
        >>> os.environ["CUDA_VISIBLE_DEVICES"] = "0,2,5"
        >>> number_of_visible_gpus()
        3
        >>> os.environ["CUDA_VISIBLE_DEVICES"] = "1,x,2"  # CUDA stops at "x"
        >>> number_of_visible_gpus()
        1
    """
    return len(cuda_physical_indices())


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
        - Returns bytes for consistency with torch.cuda.memory_allocated()
        - Works across nvidia-smi versions using standard --query-gpu interface
    """
    out = _run_nvidia_smi_query(
        f"--id={physical_device_id}",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    )
    if out is not None:
        try:
            # nvidia-smi returns memory in MiB, convert to bytes
            mib = int(out.strip())
            return mib * 1024 * 1024
        except ValueError:
            return 0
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


def _validate_cuda_index(idx_str: str, device: str) -> int:
    """Parse a CUDA device index, rejecting empty, non-integer, or negative values.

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
# "cudax4", ...) are unconstrained and validated by parse_device_string.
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


# GPU kinds a "gpu" request can resolve to on this build, in preference order.
GPU_KINDS: tuple[str, ...] = ("cuda",)

# Prefixes that share the GPU grammar: a concrete kind, or "gpu" (any GPU kind, resolved later).
_GPU_PREFIXES: tuple[str, ...] = (*GPU_KINDS, "gpu")


def parse_device_string(device: str) -> DeviceSpec:
    """Parse a device string into a structured :class:`DeviceSpec`.

    Supports CPU, the remote device string ``"modal"`` (the caller's own Modal deployment, always
    ``count`` 1), and GPUs. Every GPU prefix (``cuda``, or ``gpu`` for any GPU kind, see
    :func:`resolve_device`) shares one grammar: ``X``, ``XxN``, ``X:N``, and ``X:0,1`` or
    ``X:0,X:1``. One string names one prefix, and a GPU index may appear only once.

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

    kind = next((p for p in _GPU_PREFIXES if device == p or device.startswith((f"{p}x", f"{p}:"))), None)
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
        name = f"{kind}:{_validate_cuda_index(index, device)}"
        if name in devices:
            raise ValueError(f"Invalid device: '{device}' (names {name} twice)")
        devices.append(name)
    return DeviceSpec(kind=kind, devices=devices, count=len(devices))


_GPU_DETECT_RETRIES = 5
_GPU_DETECT_INTERVAL_S = 0.5


def _visible_gpus_after_cold_start() -> int:
    """Return the visible GPU count, re-polling briefly when nvidia-smi exists but reports none.

    A freshly scheduled GPU container can report no GPU for a moment. A host without nvidia-smi, or
    one whose ``CUDA_VISIBLE_DEVICES`` hides every GPU by its form (``""``, ``"x,0"``, ``"1,1"``),
    answers at once.
    """
    count = number_of_visible_gpus()
    if parse_cuda_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES")) == []:
        return count
    for _ in range(_GPU_DETECT_RETRIES):
        if count or not nvidia_smi_present():
            break
        time.sleep(_GPU_DETECT_INTERVAL_S)
        forget_libcuda_inventory()
        count = number_of_visible_gpus()
    return count


def resolve_device(device: str) -> str:
    """Resolve a ``gpu`` request to this machine's GPUs, passing every other device through.

    ``gpu`` and ``gpuxN`` become ``cuda`` and ``cudaxN``, and ``gpu:N`` becomes ``cuda:N``. The
    indices are virtual (``cuda:N`` is the N-th GPU ``CUDA_VISIBLE_DEVICES`` leaves visible) and are
    checked against the visible count. ``gpu`` never resolves to ``cpu``: with no GPU visible every
    ``gpu`` form raises, and running on cpu takes an explicit ``device="cpu"``.

    Args:
        device (str): Device string, e.g. ``"gpu"``, ``"gpu:1"``, ``"cuda:0"`` or ``"cpu"``.

    Returns:
        str: The concrete device to run on.

    Raises:
        ValueError: If ``gpu:N`` names a GPU past the visible count.
        RuntimeError: If a ``gpu`` form is requested and no GPU is visible.

    Examples:
        >>> resolve_device("gpu:0,1")  # two or more visible GPUs
        'cuda:0,cuda:1'
        >>> resolve_device("gpu")  # one or more visible GPUs
        'cuda'
    """
    device = device.strip()
    spec = parse_device_string(device)
    if spec.kind != "gpu":
        return device
    count = _visible_gpus_after_cold_start()
    kind = GPU_KINDS[0]
    if count == 0:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
        raise RuntimeError(
            f"device={device!r} needs a GPU, but none is visible (CUDA_VISIBLE_DEVICES={cvd}; check nvidia-smi). "
            "Set device='cpu' to run here, or device='modal' to run on your Modal deployment."
        )
    if spec.devices is None:
        if spec.count > count:
            raise ValueError(f"device={device!r} asks for {spec.count} GPUs, but only {count} are visible")
        return kind if spec.count == 1 else f"{kind}x{spec.count}"
    indices = [int(entry.split(":")[1]) for entry in spec.devices]
    if max(indices) >= count:
        raise ValueError(f"device={device!r} names GPU {max(indices)}, but only {count} are visible")
    return ",".join(f"{kind}:{index}" for index in indices)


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
    num_gpus = len(parent_device_list) if parent_device_list is not None else number_of_visible_gpus()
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


def determine_visible_devices(device: int | str | list[int | str]) -> str:
    """Return the ``CUDA_VISIBLE_DEVICES`` value for the requested devices.

    Supports single and multi-GPU device strings and correctly handles the case where
    the parent process has CUDA_VISIBLE_DEVICES set, mapping logical indices to
    physical device indices.

    When given a list, collects all CUDA indices across entries, validates them
    in a single pass (one nvidia-smi call), and returns the deduplicated physical
    indices. Non-CUDA entries (cpu) are skipped.

    Args:
        device (int | str | list[int | str]): Device specification. Accepts an int, single device string, or list of
            ints/strings (e.g. ``["cuda:0", "cuda:1"]``).

    Returns:
        str: CUDA_VISIBLE_DEVICES value (comma-separated device indices)

    Examples:
        >>> determine_visible_devices("cpu")
        ""
        >>> determine_visible_devices("cuda")
        "0"
        >>> determine_visible_devices("cuda:0")
        "0"
        >>> determine_visible_devices("cuda:0,1")
        "0,1"
        >>> determine_visible_devices("cuda:0,cuda:1")
        "0,1"
        >>> determine_visible_devices(["cuda:0", "cuda:1"])
        "0,1"

        With parent CUDA_VISIBLE_DEVICES=3,5,7:
        >>> os.environ["CUDA_VISIBLE_DEVICES"] = "3,5,7"
        >>> determine_visible_devices("cuda:0")  # Maps to physical GPU 3
        "3"
        >>> determine_visible_devices("cuda:1")  # Maps to physical GPU 5
        "5"

    Raises:
        ValueError: If device indices exceed available GPUs
    """
    parent_device_list = _get_parent_device_list()

    # List input: collect all CUDA indices, validate once, return physical indices
    if isinstance(device, list):
        all_cuda_indices: list[int] = []
        for d in device:
            if isinstance(d, int):
                all_cuda_indices.append(d)
                continue
            spec = parse_device_string(resolve_device(d))
            if spec.kind != "cuda" or spec.devices is None:
                continue
            all_cuda_indices.extend(int(dev.split(":")[1]) for dev in spec.devices)
        physical = _validate_and_map_cuda_indices(all_cuda_indices, parent_device_list)
        return ",".join(physical)

    # If we are using the CPU, set no devices to be visible
    if device == "cpu":
        return ""

    # Handle integer device index (legacy support)
    if isinstance(device, int):
        device_int = device
        num_gpus = number_of_visible_gpus()
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
        if device_int >= num_gpus:
            raise ValueError(f"Device index {device_int} >= visible GPU count ({num_gpus}); CUDA_VISIBLE_DEVICES={cvd}")
        if parent_device_list is not None:
            if device_int >= len(parent_device_list):
                raise ValueError(
                    f"Device index {device_int} exceeds parent CUDA_VISIBLE_DEVICES length ({len(parent_device_list)}); "
                    f"CUDA_VISIBLE_DEVICES={cvd}"
                )
            return parent_device_list[device_int]
        return str(device)

    # Parse device string, resolving a "gpu" request to this machine's GPUs first
    device_str = resolve_device(str(device))
    if device_str == "cpu":
        return ""
    spec = parse_device_string(device_str)

    # If auto-allocate (spec.devices is None), fall back to sequential allocation
    # Note: DeviceManager should resolve "cudax2" to specific devices before calling this
    if spec.devices is None:
        if parent_device_list is not None:
            # Map sequential indices to parent's visible devices
            return ",".join(parent_device_list[i] for i in range(min(spec.count, len(parent_device_list))))
        return ",".join(str(i) for i in range(spec.count))

    # CPU case
    if len(spec.devices) == 1 and spec.devices[0] == "cpu":
        return ""

    # Extract CUDA indices and delegate validation + mapping
    cuda_indices = [int(dev.split(":", 1)[1]) for dev in spec.devices]
    physical = _validate_and_map_cuda_indices(cuda_indices, parent_device_list)
    return ",".join(physical)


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
# GPU Memory Information
# ============================================================================


def get_gpu_memory_info() -> list[dict[str, int | str]]:
    """Get memory information for all GPUs.

    Returns detailed memory statistics for each GPU including total capacity,
    used memory, and free memory. All values are in bytes for consistency
    with other memory utilities. Covers every GPU on the machine by its
    nvidia-smi index, ignoring ``CUDA_VISIBLE_DEVICES``, for display only.

    Returns:
        list[dict[str, int | str]]: List of dicts with keys:
            - index: Physical (nvidia-smi) GPU index (int)
            - name: GPU name (str)
            - total_bytes: Total memory capacity in bytes (int)
            - used_bytes: Used memory in bytes (int)
            - free_bytes: Free memory in bytes (int)
            Empty list if nvidia-smi is not available or fails.

    Example:
        >>> mem_info = get_gpu_memory_info()
        >>> for gpu in mem_info:
        ...     print(f"GPU {gpu['index']}: {gpu['used_bytes'] / 1e9:.1f} GB / {gpu['total_bytes'] / 1e9:.1f} GB")
        GPU 0: 1.2 GB / 80.0 GB
        GPU 1: 15.3 GB / 80.0 GB
    """
    out = _run_nvidia_smi_query(
        "--query-gpu=index,name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    )
    if out is None:
        return []

    try:
        gpus: list[dict[str, int | str]] = []
        for line in out.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "total_bytes": int(parts[2]) * 1024 * 1024,  # MiB to bytes
                        "used_bytes": int(parts[3]) * 1024 * 1024,
                        "free_bytes": int(parts[4]) * 1024 * 1024,
                    }
                )
        return gpus
    except ValueError:
        return []


def get_gpu_process_memory() -> list[dict[str, int | str]]:
    """Get per-process GPU memory usage across all GPUs.

    Queries nvidia-smi for all processes currently using GPU resources and
    their memory consumption. Useful for understanding which processes are
    occupying GPU memory. Covers every GPU on the machine, ignoring
    ``CUDA_VISIBLE_DEVICES``, for display only.

    Returns:
        list[dict[str, int | str]]: List of dicts with keys:
            - gpu_index: Physical (nvidia-smi) GPU index (int), from the PCI bus ID
            - pid: Process ID (int)
            - process_name: Process name (str)
            - used_bytes: Memory used by this process in bytes (int)
            Empty list if nvidia-smi is not available, fails, or no processes
            are using GPUs.

    Example:
        >>> processes = get_gpu_process_memory()
        >>> for proc in processes:
        ...     print(
        ...         f"PID {proc['pid']} ({proc['process_name']}): {proc['used_bytes'] / 1e9:.1f} GB on GPU {proc['gpu_index']}"
        ...     )
        PID 12345 (python): 2.3 GB on GPU 0
        PID 67890 (python): 15.1 GB on GPU 1

    Note:
        GPU index is inferred from PCI bus ID by querying nvidia-smi for the mapping.
        If the mapping fails, gpu_index will be -1.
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


def display_gpu_memory_usage(
    bar_width: int = 40,
    name_width: int = 30,
    show_processes: bool = False,
    verbose: bool = False,
    devices: list[int] | None = None,
) -> None:
    """Display GPU memory usage with horizontal bar chart visualization.

    Compact, fixed-width display of GPU memory usage with optional process details.
    Shows every GPU on the machine by its nvidia-smi index, ignoring
    ``CUDA_VISIBLE_DEVICES``, so the display matches nvidia-smi. Return without
    printing when nvidia-smi reports no GPUs.

    Args:
        bar_width (int): Width of the progress bar in characters (default: 40)
        name_width (int): Maximum width for GPU name (default: 30, will be truncated)
        show_processes (bool): Show individual processes using each GPU (default: False)
        verbose (bool): If True, show full details (name, percentage). If False, show
            a compact one-line-per-GPU view. (default: False)
        devices (list[int] | None): Physical (nvidia-smi) GPU indices to display (default: None, show all).
            Example: ``[0, 1]`` shows only GPU 0 and GPU 1.

    Example output (verbose=True, show_processes=False):
        GPU 0 | NVIDIA H100 80GB HBM3      | [████░░░░░░░░░░░░░░░░░░░░] | 12.5 / 80.0 GB (15.6%)
        GPU 1 | NVIDIA H100 80GB HBM3      | [████████████████████░░░░] | 64.1 / 80.0 GB (80.1%)

    Example output (verbose=True, show_processes=True):
        GPU 0 | NVIDIA H100 80GB HBM3      | [████░░░░░░░░░░░░░░░░░░░░] | 12.5 / 80.0 GB (15.6%)
          → PID 12345 (python): 10.2 GB
          → PID 67890 (pytorch): 2.3 GB

    Example output (verbose=False):
        GPU 0: 12.5 / 80.0 GB  ████░░░░░░░░░░
        GPU 1: 64.1 / 80.0 GB  ████████████░░

    Note:
        Prints to stdout. Returns None.
        Silently returns if no GPUs are available (not an error condition).
    """
    gpu_info = get_gpu_memory_info()
    if not gpu_info:
        # Silently return - no GPU is not an error condition
        return

    # Filter to requested devices
    if devices is not None:
        device_set = set(devices)
        gpu_info = [g for g in gpu_info if g["index"] in device_set]

    # Compact mode: one short line per GPU
    if not verbose:
        compact_bar_width = 14
        for gpu in gpu_info:
            idx = gpu["index"]
            total_gb = gpu["total_bytes"] / 1e9  # type: ignore[operator]
            used_gb = gpu["used_bytes"] / 1e9  # type: ignore[operator]
            filled = int((used_gb / total_gb) * compact_bar_width) if total_gb > 0 else 0
            filled = max(0, min(filled, compact_bar_width))
            bar = "█" * filled + "░" * (compact_bar_width - filled)
            print(f"GPU {idx}: {used_gb:5.1f} / {total_gb:5.1f} GB  {bar}")
        return

    process_info = get_gpu_process_memory() if show_processes else []

    # Group processes by GPU
    processes_by_gpu: dict[int, list[dict[str, Any]]] = {}
    if show_processes:
        for proc in process_info:
            gpu_idx = proc["gpu_index"]
            if gpu_idx not in processes_by_gpu:
                processes_by_gpu[gpu_idx] = []  # type: ignore[index]
            processes_by_gpu[gpu_idx].append(proc)  # type: ignore[index]

    # Display each GPU
    for gpu in gpu_info:
        idx = gpu["index"]
        name = gpu["name"]
        # Truncate or pad GPU name to fixed width
        name_display = name[:name_width].ljust(name_width)  # type: ignore[index]

        total_bytes = gpu["total_bytes"]
        used_bytes = gpu["used_bytes"]
        total_gb = total_bytes / 1e9  # type: ignore[operator]
        used_gb = used_bytes / 1e9  # type: ignore[operator]
        utilization = (used_bytes / total_bytes) * 100 if total_bytes > 0 else 0  # type: ignore[operator]

        # Build progress bar (guaranteed to be exactly bar_width characters)
        filled = int((used_gb / total_gb) * bar_width) if total_gb > 0 else 0
        filled = max(0, min(filled, bar_width))  # Clamp to [0, bar_width]
        bar = "█" * filled + "░" * (bar_width - filled)

        # Print compact single-line format with fixed widths
        print(f"GPU {idx:2d} | {name_display} | [{bar}] | {used_gb:5.1f} / {total_gb:5.1f} GB ({utilization:5.1f}%)")

        # Print processes if requested
        if show_processes:
            gpu_processes = processes_by_gpu.get(idx, [])  # type: ignore[arg-type]
            for proc in gpu_processes:
                proc_gb = proc["used_bytes"] / 1e9  # type: ignore[operator]
                print(f"  → PID {proc['pid']:6d} ({proc['process_name']:12s}): {proc_gb:5.1f} GB")
