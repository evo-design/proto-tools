"""proto_tools/utils/compute_deps.py.

Detects GPU hardware (driver, CUDA version) and recommends compatible
PyTorch/JAX version constraints. These are injected as environment variables
into tool subprocess environments, allowing standalone scripts to consume them
without code coupling.

Environment variables exported:
    DETECTED_COMPUTE_PLATFORM: "cpu" or "cuda"
    DETECTED_DRIVER_VERSION: NVIDIA driver major version (e.g., "550")
    DETECTED_CUDA_VERSION: CUDA toolkit major version (e.g., "12")
    RECOMMENDED_TORCH_SPEC: PyTorch version constraint (e.g., "torch>=2.5,<3")
    RECOMMENDED_TORCH_INDEX: PyTorch wheel index URL for the detected CUDA variant
    RECOMMENDED_JAX_SPEC: JAX version constraint with CUDA variant
    RECOMMENDED_JAX_VARIANT: JAX CUDA variant (e.g., "cuda12")

References:
    PyTorch CUDA compatibility:
        https://github.com/pytorch/pytorch/blob/main/RELEASE.md
        https://pytorch.org/get-started/locally/
    JAX CUDA compatibility:
        https://docs.jax.dev/en/latest/installation.html
    NVIDIA driver-CUDA mapping:
        https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
        https://docs.nvidia.com/deploy/cuda-compatibility/
"""

import functools
import logging
import platform

logger = logging.getLogger(__name__)

# ============================================================================
# Compatibility Matrices
# ============================================================================
# Based on official PyTorch Release Matrix (https://github.com/pytorch/pytorch/blob/main/RELEASE.md)
# and NVIDIA driver-CUDA mapping (https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/)
#
# NVIDIA Driver → CUDA Native Support:
#   Driver 570+: CUDA 12.8
#   Driver 550-569: CUDA 12.4 (cu126 via forward compat; cu124 lacks torch 2.7+)
#   Driver 535-549: CUDA 12.2
#   Driver 525-534: CUDA 12.0-12.1
#
# PyTorch CUDA Support (stable):
#   PyTorch 2.8+: CUDA 12.8 (driver 570+)
#   PyTorch 2.5+: CUDA 12.6 (driver 550+, cu126 via forward compat)
#   PyTorch 2.4+: CUDA 12.6 (driver 525+, cu126 via CUDA forward compat, all CUDA 12.x drivers)

# PyTorch version + wheel index compatibility by NVIDIA driver major version
# Format: {min_driver_major: (min_torch, max_torch_exclusive, cuda_variant)}  # noqa: ERA001 -- format docs
# The cuda_variant maps to https://download.pytorch.org/whl/{cuda_variant}
# Sources:
#   PyTorch releases: https://github.com/pytorch/pytorch/blob/main/RELEASE.md
#   Driver → CUDA mapping: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
#   Available wheel indices: https://download.pytorch.org/whl/
_TORCH_COMPATIBILITY = {
    570: ("2.8", "3", "cu128"),  # Driver 570+ (CUDA 12.8): torch 2.8+
    550: ("2.5", "3", "cu126"),  # Driver 550-569 (CUDA 12.4+): torch 2.5+ (cu126 via CUDA forward compat)
    535: ("2.4", "3", "cu126"),  # Driver 535-549 (CUDA 12.2): cu126 works via CUDA forward compat
    525: ("2.4", "3", "cu126"),  # Driver 525-534 (CUDA 12.0-12.1): cu126 works via CUDA forward compat
    0: ("2.1", "2.4", "cu118"),  # Fallback for older drivers (CUDA 11.x era)
}

# linux-aarch64 buckets checked before _TORCH_COMPATIBILITY. The aarch64 cu128 (and cu129) wheels
# bundle an NVRTC that cannot target newer GPU architectures, so every jiterator kernel fails ("nvrtc:
# error: invalid value for --gpu-architecture"), and their rowwise fp8 torch._scaled_mm aborts with
# an arch-conditional MMA error. The cu130 wheels (torch 2.9+, driver 580+) handle both.
_AARCH64_TORCH_COMPATIBILITY = {
    580: ("2.9", "3", "cu130"),
}

# The torch release that replaces a toolkit's older pin on an index serving nothing that old.
# setup.sh reads it as RECOMMENDED_TORCH_FLOOR through proto_torch_spec. cu130 starts at torch 2.9.
_TORCH_INDEX_FLOOR = {
    "cu130": "2.9.1",
}

_TORCH_INDEX_BASE = "https://download.pytorch.org/whl"

# JAX version compatibility by NVIDIA driver major version
# Based on official JAX docs (https://docs.jax.dev/en/latest/installation.html)
# JAX cuda12 requires driver >= 525, JAX cuda13 requires driver >= 580
# Format: {min_driver_major: (min_jax_version, max_jax_version_exclusive)}  # noqa: ERA001 -- format docs
_JAX_CUDA13_MIN_DRIVER = 580

_JAX_COMPATIBILITY = {
    525: ("0.4.20", "1"),  # Driver 525+ supports jax[cuda12] (all modern versions)
    0: ("0.4.20", "1"),  # Fallback (same as above, JAX requires modern drivers)
}


# ============================================================================
# Detection Functions
# ============================================================================
def _get_torch_entry(driver_major: int, machine: str) -> tuple[str, str, str]:
    """Look up the torch compatibility entry for a driver version and CPU architecture.

    Args:
        driver_major (int): NVIDIA driver major version (e.g., 550).
        machine (str): CPU architecture as ``platform.machine()`` reports it (e.g., ``"x86_64"``).

    Returns:
        tuple[str, str, str]: (min_torch, max_torch_exclusive, cuda_variant).
    """
    if machine == "aarch64":
        for min_driver in sorted(_AARCH64_TORCH_COMPATIBILITY.keys(), reverse=True):
            if driver_major >= min_driver:
                return _AARCH64_TORCH_COMPATIBILITY[min_driver]
    for min_driver in sorted(_TORCH_COMPATIBILITY.keys(), reverse=True):
        if driver_major >= min_driver:
            return _TORCH_COMPATIBILITY[min_driver]
    return _TORCH_COMPATIBILITY[0]


def _get_torch_spec(driver_major: int, machine: str) -> str:
    """Get PyTorch version constraint for a given driver version and CPU architecture.

    Args:
        driver_major (int): NVIDIA driver major version (e.g., 550).
        machine (str): CPU architecture as ``platform.machine()`` reports it (e.g., ``"x86_64"``).

    Returns:
        str: PyTorch version constraint (e.g., ``"torch>=2.5,<3"``).
    """
    min_ver, max_ver, _ = _get_torch_entry(driver_major, machine)
    return f"torch>={min_ver},<{max_ver}"


def _get_torch_index(driver_major: int, machine: str) -> str:
    """Get PyTorch wheel index URL for a given driver version and CPU architecture.

    Args:
        driver_major (int): NVIDIA driver major version (e.g., 550).
        machine (str): CPU architecture as ``platform.machine()`` reports it (e.g., ``"x86_64"``).

    Returns:
        str: PyTorch wheel index URL (e.g., ``"https://download.pytorch.org/whl/cu124"``).
    """
    _, _, variant = _get_torch_entry(driver_major, machine)
    return f"{_TORCH_INDEX_BASE}/{variant}"


def _get_jax_spec(driver_major: int, cuda_major: int) -> tuple[str, str]:
    """Get JAX version constraint and CUDA variant for given hardware.

    Args:
        driver_major (int): NVIDIA driver major version (e.g., 550).
        cuda_major (int): CUDA toolkit major version (e.g., 12).

    Returns:
        tuple[str, str]: (jax_spec, jax_variant) - e.g., ``("jax[cuda12]>=0.6,<0.9", "cuda12")``.
    """
    # Determine JAX CUDA variant (cuda12 or cuda13)
    # JAX cuda13 requires driver >= 580, fall back to cuda12 if driver too old
    if cuda_major >= 13 and driver_major < _JAX_CUDA13_MIN_DRIVER:
        jax_variant = "cuda12"
    elif cuda_major < 12:
        jax_variant = "cuda11"
    else:
        jax_variant = f"cuda{cuda_major}"

    # Find the highest matching driver threshold
    for min_driver in sorted(_JAX_COMPATIBILITY.keys(), reverse=True):
        if driver_major >= min_driver:
            min_ver, max_ver = _JAX_COMPATIBILITY[min_driver]
            jax_spec = f"jax[{jax_variant}]>={min_ver},<{max_ver}"
            return jax_spec, jax_variant

    # Fallback to oldest supported range
    min_ver, max_ver = _JAX_COMPATIBILITY[0]
    jax_spec = f"jax[{jax_variant}]>={min_ver},<{max_ver}"
    return jax_spec, jax_variant


def min_driver_for(build: str) -> int | None:
    """Return the oldest NVIDIA driver major this module hands ``build`` to, or None for one it never picks.

    An env built for ``build`` can run on any driver at least this new.

    Args:
        build (str): A torch index variant (``"cu130"``) or a JAX CUDA variant (``"cuda13"``).

    Returns:
        int | None: The driver major, or None for a build this module never picks.
    """
    if build == "cuda13":
        return _JAX_CUDA13_MIN_DRIVER
    if build in {"cuda12", "cuda11"}:
        return 0
    drivers = [
        driver
        for table in (_TORCH_COMPATIBILITY, _AARCH64_TORCH_COMPATIBILITY)
        for driver, (_min, _max, variant) in table.items()
        if variant == build
    ]
    return min(drivers) if drivers else None


@functools.lru_cache(maxsize=1)
def detect_compute_environment() -> dict[str, str]:
    """Detect compute hardware and return recommended dependency specs.

    Cached for the lifetime of the process

    Queries GPU hardware via system_info.get_gpu_info() and returns a dict
    of environment variables containing detected hardware info and recommended
    PyTorch/JAX version constraints.

    Returns:
        dict[str, str]: Environment variables to inject into tool subprocess environments:
            DETECTED_COMPUTE_PLATFORM ("cpu" or "cuda"), DETECTED_DRIVER_VERSION,
            DETECTED_CUDA_VERSION, RECOMMENDED_TORCH_SPEC, RECOMMENDED_TORCH_INDEX,
            RECOMMENDED_JAX_SPEC, and RECOMMENDED_JAX_VARIANT.

    Examples:
        >>> env = detect_compute_environment()
        >>> # On GPU system with driver 550, CUDA 12.4:
        >>> env["DETECTED_COMPUTE_PLATFORM"]
        'cuda'
        >>> env["RECOMMENDED_TORCH_SPEC"]
        'torch>=2.5,<3'
    """
    from proto_tools.utils.system_info import get_gpu_info

    gpu_info = get_gpu_info()

    # CPU-only fallback
    if not gpu_info.available or gpu_info.count == 0:
        logger.debug("No GPU detected, recommending CPU-only PyTorch/JAX")
        return {
            "DETECTED_COMPUTE_PLATFORM": "cpu",
            "RECOMMENDED_TORCH_SPEC": "torch",
            "RECOMMENDED_TORCH_INDEX": "https://download.pytorch.org/whl/cpu",
            "RECOMMENDED_JAX_SPEC": "jax",
        }

    # Parse driver and CUDA versions
    driver_version = gpu_info.driver_version or "0"
    cuda_version = gpu_info.cuda_version or "12"  # Default to CUDA 12

    try:
        driver_major = int(driver_version.split(".")[0])
    except (ValueError, IndexError):
        logger.warning(
            f"Unparseable NVIDIA driver version {driver_version!r} (expected 'major.minor', e.g. '550.54'); "
            f"falling back to driver_major=0"
        )
        driver_major = 0

    try:
        cuda_major = int(cuda_version.split(".")[0])
    except (ValueError, IndexError):
        logger.warning(
            f"Unparseable CUDA version {cuda_version!r} (expected 'major.minor', e.g. '12.4'); defaulting to CUDA 12"
        )
        cuda_major = 12

    # Get recommended specs
    machine = platform.machine()
    torch_spec = _get_torch_spec(driver_major, machine)
    torch_index = _get_torch_index(driver_major, machine)
    jax_spec, jax_variant = _get_jax_spec(driver_major, cuda_major)

    logger.debug(
        f"Compute environment detected: platform=cuda, "
        f"driver={driver_version} (major={driver_major}), "
        f"cuda={cuda_version} (major={cuda_major})"
    )
    logger.debug(f"Recommended: PyTorch {torch_spec} (index: {torch_index}), JAX {jax_spec}")

    env = {
        "DETECTED_COMPUTE_PLATFORM": "cuda",
        "DETECTED_DRIVER_VERSION": str(driver_major),
        "DETECTED_CUDA_VERSION": str(cuda_major),
        "RECOMMENDED_TORCH_SPEC": torch_spec,
        "RECOMMENDED_TORCH_INDEX": torch_index,
        "RECOMMENDED_JAX_SPEC": jax_spec,
        "RECOMMENDED_JAX_VARIANT": jax_variant,
    }
    if floor := _TORCH_INDEX_FLOOR.get(torch_index.rsplit("/", 1)[-1]):
        env["RECOMMENDED_TORCH_FLOOR"] = floor

    # Export GPU compute capability for CUDA JIT compilation.
    # Use major.0 since nvcc/PyTorch only recognize major versions (e.g., "12.0" not "12.1").
    if gpu_info.devices:
        cc = gpu_info.devices[0].compute_capability
        if cc:
            cc_major = cc.split(".")[0]
            env["TORCH_CUDA_ARCH_LIST"] = f"{cc_major}.0"
            # flash-attn ignores TORCH_CUDA_ARCH_LIST and builds four archs by default. Every linux-aarch64
            # build compiles from source on the GPU that runs it, so build just that GPU's arch family.
            # A toolkit that builds it passes the user's own value through env_vars.txt, which wins over this.
            if machine == "aarch64":
                env["FLASH_ATTN_CUDA_ARCHS"] = f"{cc_major}0"

    return env
