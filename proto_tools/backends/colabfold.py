"""The ``colabfold`` backend: native CUDA and Metal ports of structure prediction and design models.

Supports two device kinds: ``sokrypton/colabfold-cuda`` on NVIDIA GPUs (``cuda``) and
``sokrypton/colabfold-metal`` on Apple Silicon (``mps``). Both ship as pinned release tarballs from
``evo-design/colabfold-binaries``, installed into the shared ``colabfold`` environment.

The upstream ports are by Sergey Ovchinnikov (``github.com/sokrypton/colabfold-cuda``,
``github.com/sokrypton/colabfold-metal``) under the Beerware license; model weights remain under
their respective authors' licenses.

A toolkit opts in by adding a ``standalone_colabfold/`` directory (with ``shared_env.txt`` set to
``colabfold``) and adding ``COLABFOLD`` with its supported device kinds to
``supported_backend_devices``. Settings unsupported on a single build are keyed by
``"colabfold:cuda"`` or ``"colabfold:mps"``; settings unsupported on both are keyed by
``"colabfold"``.

Tools must import this module before defining their config classes so the backend is registered
before ``supported_backend_devices`` is validated.
"""

from __future__ import annotations

import platform

from proto_tools.backends import BackendSpec, platform_key, register_backend

COLABFOLD = "colabfold"

# Lowest NVIDIA driver each CUDA variant needs (colabfold-binaries variants.json).
_DRIVER_FLOOR = {"cu126": 525, "cu128": 570}

# Lowest compute capability each Linux platform's builds carry native code for.
_MIN_COMPUTE_CAPABILITY = {"linux-x86_64": (7, 5), "linux-aarch64": (8, 0)}

_APPLE_SILICON = "darwin-arm64"
_MIN_MACOS = (13, 0)


def colabfold_variant(platform_name: str, compute_capability: tuple[int, int] | None) -> str:
    """Select the ``colabfold-binaries`` build variant for a machine.

    Apple Silicon uses ``"metal"``. Blackwell GPUs (compute capability 10.x or 12.x) and
    ``linux-aarch64`` machines use ``"cu128"``. All other NVIDIA GPUs use ``"cu126"`` regardless of
    driver version, since it has the broadest platform coverage and runs on every driver that
    supports ``cu128``.

    Args:
        platform_name (str): Platform key, e.g. ``"linux-x86_64"``.
        compute_capability (tuple[int, int] | None): GPU compute capability as ``(major, minor)``,
            or ``None`` on macOS.

    Returns:
        str: Variant name: ``"metal"``, ``"cu128"``, or ``"cu126"``.
    """
    if platform_name == _APPLE_SILICON:
        return "metal"
    if platform_name == "linux-aarch64" or (compute_capability is not None and compute_capability[0] >= 10):
        return "cu128"
    return "cu126"


def _mps_reason() -> str | None:
    """Return why this Mac cannot run the Metal build, or ``None`` if supported."""
    release = platform.mac_ver()[0]
    try:
        version = tuple(int(part) for part in release.split(".")[:2])
    except ValueError:
        return f"it needs macOS {_MIN_MACOS[0]} or newer, and this Mac reports version {release!r}"
    if version < _MIN_MACOS:
        return f"it needs macOS {_MIN_MACOS[0]} or newer, and this Mac runs {release}"
    return None


def _cuda_reason(platform_name: str, device: str) -> str | None:
    """Return why this machine cannot run a CUDA build on ``device``, or ``None`` if supported."""
    from proto_tools.utils.device import cuda_physical_indices, parse_device_string
    from proto_tools.utils.system_info import get_gpu_info

    gpu = get_gpu_info()
    if not gpu.available or not gpu.devices:
        return "it needs an NVIDIA GPU, and nvidia-smi reports none"
    spec = parse_device_string(device)
    index = int(spec.devices[0].split(":")[1]) if spec.devices else 0
    physical = cuda_physical_indices()
    if index >= len(physical) or physical[index] is None:
        return f"device={device!r} names no GPU nvidia-smi reports"
    by_index = {d.index: d for d in gpu.devices}
    card = by_index.get(physical[index])  # type: ignore[arg-type]
    if card is None:
        return f"device={device!r} names no GPU nvidia-smi reports"
    try:
        major, minor = (int(part) for part in card.compute_capability.split(".")[:2])
    except ValueError:
        return f"nvidia-smi reports no compute capability for {card.name} ({card.compute_capability!r})"
    floor = _MIN_COMPUTE_CAPABILITY[platform_name]
    if (major, minor) < floor:
        return (
            f"{card.name} has compute capability {major}.{minor}, and the {platform_name} builds need "
            f"{floor[0]}.{floor[1]} or newer"
        )
    variant = colabfold_variant(platform_name, (major, minor))
    try:
        driver = int((gpu.driver_version or "").split(".")[0])
    except ValueError:
        return f"nvidia-smi reports no NVIDIA driver version ({gpu.driver_version!r})"
    if driver < _DRIVER_FLOOR[variant]:
        return (
            f"its {variant} build for {card.name} needs NVIDIA driver {_DRIVER_FLOOR[variant]} or newer, "
            f"and this machine has {gpu.driver_version}"
        )
    return None


def colabfold_hardware_reason(device: str) -> str | None:
    """Return why ``colabfold`` cannot run on ``device`` on this machine, or ``None`` if supported.

    Args:
        device (str): Local device string, e.g. ``"cuda:1"`` or ``"mps:0"``.

    Returns:
        str | None: Explanation of what is missing or unsupported, or ``None`` if supported.
    """
    from proto_tools.utils.device import parse_device_string

    here = platform_key()
    kind = parse_device_string(device).kind
    if here == _APPLE_SILICON:
        return _mps_reason() if kind == "mps" else f"on a Mac it runs on mps, not device={device!r}"
    if here in _MIN_COMPUTE_CAPABILITY:
        return _cuda_reason(here, device) if kind == "cuda" else f"on Linux it runs on cuda, not device={device!r}"
    return f"it ships builds for {sorted([*_MIN_COMPUTE_CAPABILITY, _APPLE_SILICON])}, not {here}"


register_backend(
    BackendSpec(
        name=COLABFOLD,
        label="ColabFold native",
        description="Native CUDA and Metal ports of the model (no PyTorch or JAX), from colabfold-binaries.",
        hardware_reason=colabfold_hardware_reason,
        preferred_on=frozenset({_APPLE_SILICON}),
    )
)
