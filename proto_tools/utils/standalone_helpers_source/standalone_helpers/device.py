"""Device environment, resolution, and movement helpers for standalone scripts.

Three related concerns live together here:

1. **Device Environment** — translate logical device strings into the
   ``CUDA_VISIBLE_DEVICES`` and JAX environment variables needed by an
   ephemeral CLI subprocess spawned from a persistent worker.
2. **Device Resolution** — map a device string (``"cuda:0"``) to the
   framework-specific device object (``jax.Device``).
3. **Device Movement** — move a PyTorch model between devices with proper GPU
   memory cleanup. JAX tools pin their device and respawn instead of moving.

Device strings name a kind: ``cpu``, ``cuda`` (NVIDIA GPUs) or ``mps`` (the Apple GPU, always
``mps:0``). Helpers that touch an accelerator dispatch on that kind through :func:`device_kind`.
"""

import functools
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from .proto_logging import get_logger

logger = get_logger(__name__)


def device_kind(device: str) -> str:
    """Return the kind a device string names: ``"cpu"``, ``"cuda"`` or ``"mps"``.

    Args:
        device (str): A device string, e.g. ``"cuda:0,cuda:1"``, ``"mps"`` or ``"cpu"``.

    Returns:
        str: The part before the first ``:``, ``x`` count or ``,``.

    Raises:
        ValueError: If the string names none of these kinds.
    """
    head = device.strip().split(",")[0].split(":")[0]
    for kind in ("cpu", "cuda", "mps"):
        if head == kind or (kind != "cpu" and head.startswith(f"{kind}x") and head[len(kind) + 1 :].isdigit()):
            return kind
    raise ValueError(f"unrecognized device {device!r}; expected 'cpu', 'cuda[:N]' or 'mps[:0]'")


def empty_cache(device: str) -> None:
    """Free PyTorch's cached allocator memory on ``device``'s kind. No-op for cpu or without torch.

    Args:
        device (str): The device whose cache to free, e.g. ``"cuda:1"`` or ``"mps:0"``.
    """
    kind = device_kind(device)
    if kind == "cpu":
        return
    try:
        import torch
    except ImportError:
        return
    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif kind == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ============================================================================
# Device Environment (subprocess CUDA_VISIBLE_DEVICES & JAX env vars)
# ============================================================================


def _parse_cuda_indices(device: str) -> list[int] | None:
    """Parse a CUDA device string into a list of integer device indices.

    Supports formats:
        "cuda:0"         → [0]
        "cuda:2"         → [2]
        "cuda:0,1"       → [0, 1]
        "cuda:2,3"       → [2, 3]
        "cuda:0,cuda:1"  → [0, 1]

    Args:
        device (str): Device string starting with "cuda:".

    Returns:
        list[int] | None: List of integer indices, or None if the device string is malformed
            (missing "cuda:" prefix or non-integer index components).
    """
    if not device.startswith("cuda:"):
        return None

    indices_str = device[5:]  # Remove "cuda:" prefix
    indices = []

    for raw_part in indices_str.split(","):
        part = raw_part.strip()
        # Remove nested "cuda:" prefix (handles "cuda:0,cuda:1" format)
        part = part.removeprefix("cuda:")
        try:
            indices.append(int(part))
        except ValueError:
            return None

    return indices


def parse_cuda_visible_devices(raw: str | None) -> list[str] | None:
    """Return the ``CUDA_VISIBLE_DEVICES`` entries the CUDA runtime honours, checking only their form.

    A copy of ``proto_tools.utils.device.parse_cuda_visible_devices`` without the nvidia-smi checks
    (tool workers cannot import proto_tools; a parity test keeps the two in step). The runtime reads
    left to right, trims each entry, and stops at the first one that is empty, malformed, or switches
    between index and UUID form; a GPU named twice makes it refuse the whole list.

    Args:
        raw (str | None): The variable's value, or None when it is unset.

    Returns:
        list[str] | None: None when unset; otherwise the honoured entries, possibly empty.
    """
    if raw is None:
        return None
    honoured: list[str] = []
    for entry in (part.strip() for part in raw.split(",")):
        if not entry.isascii():  # str.isdigit accepts digits such as "²", which CUDA does not
            break
        if honoured and entry.isdigit() != honoured[0].isdigit():
            break
        if entry.isdigit():
            name = str(int(entry))
        elif entry.startswith(("GPU-", "MIG-")):
            name = entry
        else:
            break
        if name in honoured:
            return []
        honoured.append(name)
    return honoured


# Exits 0 only when the CUDA driver reports GPU 0 as integrated (CU_DEVICE_ATTRIBUTE_INTEGRATED = 18).
_INTEGRATED_GPU_QUERY = """
import ctypes, sys
cuda = ctypes.CDLL("libcuda.so.1")
device, integrated = ctypes.c_int(), ctypes.c_int()
failed = (
    cuda.cuInit(0)
    or cuda.cuDeviceGet(ctypes.byref(device), 0)
    or cuda.cuDeviceGetAttribute(ctypes.byref(integrated), 18, device)
)
sys.exit(0 if not failed and integrated.value else 1)
"""


@functools.cache
def gpu_shares_system_memory() -> bool:
    """Report whether GPU 0 is an integrated GPU, whose memory is the host's RAM.

    The driver is asked in a short-lived child process, so the caller never calls ``cuInit``
    and can still fork without exec afterwards (DataLoader workers, multiprocessing). Any
    failure, including a missing driver, reads as a discrete GPU.
    """
    try:
        query = subprocess.run(  # noqa: S603 -- fixed script run by this interpreter
            [sys.executable, "-I", "-c", _INTEGRATED_GPU_QUERY], capture_output=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return query.returncode == 0


def _apply_jax_subprocess_env(env: dict[str, str]) -> dict[str, str]:
    """Apply JAX environment settings based on subprocess GPU visibility.

    CLI subprocesses are ephemeral (run one job and exit), so JAX preallocation
    is fine and even beneficial for performance. This undoes the preallocation
    restrictions set by persistent_worker.py for the long-lived worker process,
    except on an integrated GPU: there the preallocated 75% is taken from host RAM,
    and the host's OOM killer terminates the subprocess.

    Args:
        env (dict[str, str]): Environment variables dict to modify in-place.

    - If CUDA_VISIBLE_DEVICES grants GPU access: remove preallocation restrictions
      so JAX can fully utilize the allocated GPU(s), unless the GPU shares system memory.
    - If CUDA_VISIBLE_DEVICES is empty (CPU-only): set JAX_PLATFORMS=cpu to
      prevent JAX from probing for GPUs.
    """
    if parse_cuda_visible_devices(env.get("CUDA_VISIBLE_DEVICES", "")):
        # Subprocess has GPU access; allow JAX preallocation (ephemeral process)
        if not gpu_shares_system_memory():
            env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
            env.pop("XLA_PYTHON_CLIENT_ALLOCATOR", None)
        env.pop("JAX_PLATFORMS", None)
    else:
        # No GPUs; force CPU-only so JAX doesn't probe for devices
        env["JAX_PLATFORMS"] = "cpu"
    return env


def get_subprocess_device_env(device: str) -> dict[str, str]:
    """Get environment for CLI subprocess with correct device visibility.

    When the tool process has CUDA_VISIBLE_DEVICES set, this function maps
    logical device indices to physical GPU indices for CLI subprocesses.
    Also configures JAX environment variables: CLI subprocesses are ephemeral,
    so JAX preallocation is re-enabled for GPU subprocesses (undoing the
    restriction set by persistent_worker.py for the long-lived worker).

    The Apple GPU (``"mps"``, ``"mps:0"``) has no visibility variable, so the environment is
    returned unchanged.

    Args:
        device (str): Logical device string (e.g., "cuda:0", "cuda:2", "cuda:0,1", "cuda:2,3", "mps:0")

    Returns:
        dict[str, str]: Environment dict with CUDA_VISIBLE_DEVICES set to physical GPU indices
            and JAX environment variables configured appropriately.

    Examples:
        Parent environment: CUDA_VISIBLE_DEVICES=0,1,5,7

        get_subprocess_device_env("cuda:0")
        # Returns: {..., "CUDA_VISIBLE_DEVICES": "0"}

        get_subprocess_device_env("cuda:2")
        # Returns: {..., "CUDA_VISIBLE_DEVICES": "5"}

        get_subprocess_device_env("cuda:2,3")
        # Returns: {..., "CUDA_VISIBLE_DEVICES": "5,7"}

    How it works:
        1. Worker subprocess inherits parent's CUDA_VISIBLE_DEVICES (e.g., "0,1,5,7")
        2. Tool requests logical device (e.g., "cuda:2")
        3. This function maps logical index 2 → physical GPU 5
        4. CLI subprocess gets CUDA_VISIBLE_DEVICES=5
        5. CLI sees physical GPU 5 as its only device (cuda:0)
    """
    env = os.environ.copy()

    if device in ("mps", "mps:0"):
        return env

    # Normalize bare "cuda" to "cuda:0" for single-GPU environments without a DeviceManager.
    if device == "cuda":
        device = "cuda:0"

    # Handle CPU device
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        return _apply_jax_subprocess_env(env)

    # Parse logical device indices from device string
    indices = _parse_cuda_indices(device)
    if indices is None:
        raise ValueError(
            f"get_subprocess_device_env: unrecognized device {device!r}; expected 'cpu', 'cuda[:N]' or 'mps[:0]'"
        )

    # Get parent's CUDA_VISIBLE_DEVICES to map logical → physical indices
    parent_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    parent_devices = parse_cuda_visible_devices(parent_visible)

    if parent_devices is None:
        # No parent CUDA_VISIBLE_DEVICES; use the logical indices directly.
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(idx) for idx in indices)
        return _apply_jax_subprocess_env(env)

    for idx in indices:
        if idx >= len(parent_devices):
            raise RuntimeError(
                f"get_subprocess_device_env: device index {idx} out of range "
                f"(parent CUDA_VISIBLE_DEVICES={parent_visible!r} honours {parent_devices})"
            )

    physical_devices = [parent_devices[idx] for idx in indices]
    env["CUDA_VISIBLE_DEVICES"] = ",".join(physical_devices)

    logger.debug(f"Mapped device '{device}' to physical GPUs: {env['CUDA_VISIBLE_DEVICES']} (parent: {parent_visible})")

    return _apply_jax_subprocess_env(env)


# ============================================================================
# Device Resolution (device string → framework device object)
# ============================================================================


def resolve_jax_device(device: str) -> Any:
    """Resolve a device string like 'cuda:0' to a JAX device object.

    Handles the cuda→gpu backend conversion that JAX requires.

    Args:
        device (str): Device string (e.g., "cpu", "cuda", "cuda:0", "cuda:1")

    Returns:
        Any: jax.Device object for the specified device.

    Raises:
        ValueError: If the device index is out of range, or the device is the Apple GPU, which JAX
            does not support.
        ImportError: If JAX is not installed.
    """
    if device_kind(device) == "mps":
        raise ValueError(f"JAX cannot run on {device!r}: it has no Apple GPU backend. Use 'cpu' or a cuda device.")

    import jax

    if device == "cpu":
        return jax.devices("cpu")[0]

    device_idx: int
    if ":" in device:
        backend, device_idx_str = device.split(":", 1)
        device_idx = int(device_idx_str)
    else:
        backend = device
        device_idx = 0

    # JAX uses "gpu" not "cuda"
    if backend == "cuda":
        backend = "gpu"

    try:
        devices = jax.devices(backend)
    except RuntimeError as e:
        if backend != "gpu" or "No visible GPU devices" not in str(e):
            raise
        import time

        if hasattr(jax, "clear_backends"):
            jax.clear_backends()
        time.sleep(5.0)
        devices = jax.devices(backend)
    if device_idx >= len(devices):
        raise ValueError(f"Device {device} not available. Only {len(devices)} {backend} device(s) found.")
    return devices[device_idx]


# ============================================================================
# Device Movement (moving models/params between devices)
# ============================================================================


def set_current_cuda_device(device: str) -> None:
    """Make the first GPU ``device`` names PyTorch's current CUDA device.

    A worker that is not pinned sees every GPU, and code that does not take a device argument
    (``.cuda()``, a bare ``"cuda"``, ``torch.cuda.current_device()``, Triton kernel launches,
    ``empty_cache()``) uses the current device, which starts as GPU 0. Call this with the leased
    device before anything touches CUDA, so that code lands on the lease. A literal ``"cuda:0"``
    is not affected, nor is anything that already passes an explicit device.

    CUDA only: callers check ``device_kind(device) == "cuda"`` before calling. No-op for a bare
    ``"cuda"`` (no index), a malformed index, or when torch or CUDA is unavailable. For a
    multi-GPU lease (``"cuda:2,3"``) the first GPU becomes current.

    Args:
        device (str): Device string, e.g. ``"cuda:1"``.

    Raises:
        ValueError: If ``device`` is not a CUDA device.
    """
    if device_kind(device) != "cuda":
        raise ValueError(f"set_current_cuda_device needs a CUDA device, got {device!r}")
    indices = _parse_cuda_indices(device)
    if not indices:
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.set_device(indices[0])


# torch device types that are GPUs
_TORCH_GPU_TYPES = ("cuda", "mps")

# The plain-attribute tensors ``_move_unregistered_tensors`` moved off a GPU to the CPU, as
# (module path, attribute) pairs on the root module, so a later move back to a GPU returns them.
_OFFLOADED_ATTRS = "_proto_offloaded_tensor_attrs"


def _move_unregistered_tensors(module: Any, new_device: str, copy: Callable[[Any], Any] | None = None) -> int:
    """Move tensors that a module tree holds as plain attributes, which ``nn.Module.to`` skips.

    ``.to()`` moves only registered parameters and buffers. Models also cache tensors as plain
    attributes (rotary ``cos``/``sin`` tables, a time vector, a reference to a parameter whose
    owning module left the tree), and after a move those still point at the old device, so the
    next forward pass mixes devices. Each such tensor on a GPU (cuda or mps) other than
    ``new_device`` is moved. One this helper moved to the CPU (an offload) is remembered and moved
    back when the model returns to a GPU; tensors the model keeps on the CPU on purpose are left alone. A
    parameter moves in place (``.data``), so every reference to it follows, and a cached tensor is
    replaced.

    Args:
        module (Any): The root ``nn.Module``.
        new_device (str): Target device string.
        copy (Callable[[Any], Any] | None): Moves one tensor to ``new_device``, for a move between
            GPUs (``_gpu_to_gpu_copier``); ``None`` uses ``tensor.to(new_device)``.

    Returns:
        int: How many tensors were moved.
    """
    import torch

    target = torch.device(new_device.split(",")[0])
    if target.type in _TORCH_GPU_TYPES and target.index is None:
        target = torch.device(target.type, 0)  # tensors on a GPU always carry an index
    move = copy if copy is not None else (lambda tensor: tensor.to(target))
    offloaded: set[tuple[str, str]] = getattr(module, _OFFLOADED_ATTRS, set())
    still_offloaded: set[tuple[str, str]] = set()
    moved = 0
    for sub_name, sub in module.named_modules():
        for name, value in list(vars(sub).items()):
            if name in ("_parameters", "_buffers") or not isinstance(value, torch.Tensor):
                continue
            key = (sub_name, name)
            on_other_gpu = value.device.type in _TORCH_GPU_TYPES and value.device != target
            returning = value.device.type == "cpu" and target.type in _TORCH_GPU_TYPES and key in offloaded
            if not (on_other_gpu or returning):
                if value.device.type == "cpu" and key in offloaded:
                    still_offloaded.add(key)
                continue
            if isinstance(value, torch.nn.Parameter):
                # A parameter whose owning module left the tree: move it in place so every
                # reference (e.g. the module that still uses it) follows.
                value.data = move(value.data)
            else:
                # A cached tensor. Replace it, since a tensor made under inference_mode
                # cannot have its .data reassigned.
                setattr(sub, name, move(value))
            if target.type == "cpu":
                still_offloaded.add(key)
            moved += 1
    setattr(module, _OFFLOADED_ATTRS, still_offloaded)
    return moved


# ``cudaErrorPeerAccessAlreadyEnabled``: enabling peer access a second time is not a failure.
_CUDA_PEER_ACCESS_ALREADY_ENABLED = 704


@functools.cache
def _cudart() -> Any:
    """The CUDA runtime PyTorch loaded into this process, through ``ctypes``; ``None`` if not found.

    Found through ``/proc/self/maps`` rather than by name, so it is the same library (and version)
    PyTorch itself uses, whichever CUDA build the env installed.
    """
    import ctypes

    try:
        with open("/proc/self/maps") as maps:
            path = next(line.split()[-1] for line in maps if "libcudart.so" in line)
        lib = ctypes.CDLL(path)
        lib.cudaMemcpyPeerAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    except (OSError, StopIteration, AttributeError):
        return None
    return lib


def _gpu_to_gpu_copier(old_device: str, new_device: str) -> Callable[[Any], Any] | None:
    """A tensor mover for a move from one GPU straight to another, or ``None`` when not one.

    PyTorch's own GPU-to-GPU copy (``tensor.to``, ``copy_``) is direct, but the first one in a
    process also builds an event pool that pre-creates events on *every* visible GPU (``Copy.cu``'s
    ``getEventFromPool``, ``c10::cuda::CUDAEventPool``), which opens a CUDA context (~500 MB) on
    each, including GPUs leased to other tools. This copies each tensor with
    ``cudaMemcpyPeerAsync`` instead: the same direct transfer over NVLink or PCIe, at the same
    speed, touching only the two GPUs involved.

    Args:
        old_device (str): The device the tensors are on, e.g. ``"cuda:1"``.
        new_device (str): The device to move them to, e.g. ``"cuda:0"``.

    Returns:
        Callable[[Any], Any] | None: Moves one tensor and returns the copy; tensors it cannot
            copy as raw memory (not on ``old_device``, sparse, or not dense) go through
            ``tensor.to``. ``None`` unless both devices are single GPUs that differ and the CUDA
            runtime was found.
    """
    old, new = _parse_cuda_indices(old_device), _parse_cuda_indices(new_device)
    if not old or not new or len(old) != 1 or len(new) != 1 or old == new:
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    rt = _cudart()
    if rt is None:
        return None
    src, dst = old[0], new[0]
    target = torch.device("cuda", dst)

    # Peer access lets the copy go over NVLink or PCIe peer-to-peer; enabling it opens no context
    # beyond the two GPUs. Without it the driver stages the copy, which is still correct.
    if torch.cuda.can_device_access_peer(dst, src):
        for device, peer in ((dst, src), (src, dst)):
            with torch.cuda.device(device):
                rc = rt.cudaDeviceEnablePeerAccess(peer, 0)
            if rc == _CUDA_PEER_ACCESS_ALREADY_ENABLED:
                rt.cudaGetLastError()  # clear it, or PyTorch's next error check would raise it

    def copy(tensor: Any) -> Any:
        dense = tensor.is_contiguous() or any(
            tensor.dim() == rank and tensor.is_contiguous(memory_format=fmt)
            for rank, fmt in ((4, torch.channels_last), (5, torch.channels_last_3d))
        )
        if tensor.device != torch.device("cuda", src) or tensor.layout != torch.strided or not dense:
            return tensor.to(target)
        out = torch.empty_like(tensor, device=target)  # same strides: a dense block of the same bytes
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes:
            torch.cuda.current_stream(src).synchronize()  # writes to the source are finished
            stream = torch.cuda.current_stream(dst)
            rc = rt.cudaMemcpyPeerAsync(out.data_ptr(), dst, tensor.data_ptr(), src, nbytes, stream.cuda_stream)
            if rc != 0:
                raise RuntimeError(f"cudaMemcpyPeerAsync cuda:{src} -> cuda:{dst} failed with CUDA error {rc}")
            # Before the source can be freed and its memory reused
            stream.synchronize()
        if tensor.requires_grad and not isinstance(tensor, torch.nn.Parameter):
            out.requires_grad_()  # as tensor.to would keep it; a Parameter's flag stays on the Parameter
        return out

    return copy


def move_model_to_device(
    model_or_params: Any,
    old_device: str,
    new_device: str,
    custom_move_fn: Callable[[Any, str, str], Any] | None = None,
) -> Any:
    """Move a model or params to a different device with proper GPU memory cleanup.

    This helper standardizes in-process device movement for PyTorch tools and
    ensures GPU memory is freed when moving off a GPU (cuda or mps). JAX tools do not
    move in-process — they set ``pin_visible_devices`` and respawn on a device
    change (their CUDA_VISIBLE_DEVICES is fixed per worker) — so there is no JAX
    path here.

    For PyTorch models (nn.Module or objects with .to()):
        - Calls model.to(new_device); a module or tensor moving from one GPU to another is copied
          directly with ``cudaMemcpyPeerAsync`` instead, at the same speed, since PyTorch's own
          GPU-to-GPU copy opens a CUDA context on every visible GPU (``_gpu_to_gpu_copier``)
        - Frees the old GPU's cached memory (``empty_cache``) when moving off it
        - Makes a CUDA ``new_device`` the current CUDA device (``set_current_cuda_device``), so later
          ``.cuda()``, bare ``"cuda"`` and Triton launches follow the model

    For non-ML models (CLI tools, etc.):
        - Returns as-is (no device movement needed)

    For opaque third-party models:
        - Pass custom_move_fn to override default behavior (e.g., full reload)

    Args:
        model_or_params (Any): PyTorch model, JAX params pytree (dict), or any object.
        old_device (str): Current device string (e.g., "cuda:0", "cpu")
        new_device (str): Target device string (e.g., "cuda:1", "cpu")
        custom_move_fn (Callable[[Any, str, str], Any] | None): Optional custom function for specialized device movement.
                       If provided, this function is called instead of default behavior.
                       Should have signature: (model_or_params, old_device, new_device) -> model_or_params.
                       Use for opaque models that can't be moved via .to() or device_put().

    Returns:
        Any: Model or params on the new device.

    Example:
        >>> self.model = move_model_to_device(self.model, self.device, device)
        >>> self.device = device

    Example:
        >>> self.params = move_model_to_device(self.params, self.device, device)
        >>> self.device = device

    Example:
        >>> def _reload(model, old, new):
        ...     return None  # Model will be recreated by self.load()
        >>> self.model = move_model_to_device(self.model, self.device, device, custom_move_fn=_reload)
        >>> self.load(device)

    Note:
        This helper is automatically copied to each tool's standalone/ directory.
        It must work in isolated environments with only tool-specific dependencies.
    """
    # If custom function provided, use it but still ensure GPU cleanup
    if custom_move_fn is not None:
        model_or_params = custom_move_fn(model_or_params, old_device, new_device)
        # Free the old GPU's cache as a safety net; a second empty_cache() is harmless
        empty_cache(old_device)
        if device_kind(new_device) == "cuda":
            set_current_cuda_device(new_device)
        return model_or_params

    # Try PyTorch first (most common case for GPU tools)
    try:
        import torch

        # Check if model has PyTorch's .to() method
        if hasattr(model_or_params, "to") and callable(model_or_params.to):
            # Between two GPUs, copy directly without PyTorch's copy path, which would open a CUDA
            # context on every visible GPU (see _gpu_to_gpu_copier). Objects that are neither a
            # module nor a tensor only offer their own .to(), so they move with it.
            copy = _gpu_to_gpu_copier(old_device, new_device)
            if copy is not None and isinstance(model_or_params, torch.nn.Module):
                model_or_params._apply(copy)  # what Module.to does, with this copy per tensor
            elif copy is not None and isinstance(model_or_params, torch.Tensor):
                model_or_params = copy(model_or_params)
            else:
                copy = None
                model_or_params = model_or_params.to(new_device)
            if isinstance(model_or_params, torch.nn.Module):
                _move_unregistered_tensors(model_or_params, new_device, copy=copy)

            # Free the old GPU's memory while it is still current
            empty_cache(old_device)
            if device_kind(new_device) == "cuda":
                set_current_cuda_device(new_device)

            return model_or_params
    except ImportError:
        # PyTorch not available - not a PyTorch tool
        pass

    # Not a PyTorch model - return as-is (CLI tools, or JAX tools which pin + respawn instead of moving).
    return model_or_params
