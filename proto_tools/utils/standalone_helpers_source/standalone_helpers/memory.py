"""Memory statistics helpers for standalone scripts.

Provides a unified shape for memory reporting across PyTorch and JAX so
DeviceManager can query ``get_memory_stats()`` on any tool without
framework-specific glue.
"""

import os
import resource
import sys
from typing import Any

from .device import device_kind
from .proto_logging import get_logger

logger = get_logger(__name__)

# Reported when the active XLA allocator (e.g. XLA_PYTHON_CLIENT_ALLOCATOR=platform) keeps no memory stats.
JAX_UNTRACKED_MEMORY_REASON = "Active XLA allocator does not track memory stats"


def get_pytorch_memory_stats(device: int | str = 0) -> dict[str, Any]:
    """Helper for PyTorch tools to report memory stats.

    Args:
        device (int | str): CUDA device index (int) or device string (e.g. ``"cuda:0"``, ``"mps:0"``, ``"cpu"``).

    Returns:
        dict[str, Any]: Dict with memory statistics or {"available": False} if not available.
            Keys when available:
            - available (bool): Whether memory stats are available
            - framework (str): "pytorch"
            - allocated_bytes (int): Currently allocated GPU memory in bytes
            - reserved_bytes (int): Reserved GPU memory in bytes (PyTorch cache; for mps, what the
              Metal driver holds for this process)
            - max_allocated_bytes (int): Peak allocated memory since program start (CUDA only;
              PyTorch does not track peak memory on MPS)
            - scope (str): ``"process"`` for CPU. PyTorch does not track CPU tensor allocations, so
              ``allocated_bytes`` (Linux only) and ``max_allocated_bytes`` report the worker
              process's current and peak resident memory, which includes more than tensors

    Example:
        >>> stats = get_pytorch_memory_stats(0)
        >>> if stats["available"]:
        ...     print(f"GPU using {stats['allocated_bytes'] / 1e9:.2f} GB")
    """
    if isinstance(device, str) and device_kind(device) == "cpu":
        return _process_memory_stats()
    try:
        import torch

        if isinstance(device, str) and device_kind(device) == "mps":
            if not torch.backends.mps.is_available():
                return {"available": False, "framework": "pytorch", "reason": "MPS not available"}
            return {
                "available": True,
                "framework": "pytorch",
                "allocated_bytes": torch.mps.current_allocated_memory(),
                "reserved_bytes": torch.mps.driver_allocated_memory(),
            }

        if not torch.cuda.is_available():
            return {"available": False, "framework": "pytorch", "reason": "CUDA not available"}

        return {
            "available": True,
            "framework": "pytorch",
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
        }
    except Exception as e:
        return {"available": False, "framework": "pytorch", "reason": str(e)}


def _process_memory_stats() -> dict[str, Any]:
    """Report this process's resident memory: peak RSS on all platforms, and current RSS where ``/proc`` is available."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats: dict[str, Any] = {
        "available": True,
        "framework": "pytorch",
        "scope": "process",
        "max_allocated_bytes": peak if sys.platform == "darwin" else peak * 1024,  # macOS reports bytes, Linux KiB
    }
    try:
        with open("/proc/self/statm") as statm:
            stats["allocated_bytes"] = int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        pass
    else:  # Linux updates ru_maxrss lazily, so current RSS can briefly read above it
        stats["max_allocated_bytes"] = max(stats["max_allocated_bytes"], stats["allocated_bytes"])
    return stats


def get_jax_memory_stats(device_index: int = 0) -> dict[str, Any]:
    """Helper for JAX tools to report GPU memory stats.

    Args:
        device_index (int): JAX device index (default 0)

    Returns:
        dict[str, Any]: Dict with memory statistics, or {"available": False} with a ``reason`` if not
            available. The reason is ``JAX_UNTRACKED_MEMORY_REASON`` when the active XLA allocator
            keeps no stats, as with the platform allocator persistent workers use.
            Keys when available (standardized across frameworks):
            - available (bool): Whether memory stats are available
            - framework (str): "jax"
            - allocated_bytes (int): Currently allocated memory (standardized key)
            - max_allocated_bytes (int): Peak memory usage (standardized key)
            - device_kind (str): Device type (e.g., "gpu", "cpu")

            Legacy JAX-specific keys (for backwards compatibility):
            - bytes_in_use (int): Same as allocated_bytes
            - peak_bytes_in_use (int): Same as max_allocated_bytes

    Example:
        >>> stats = get_jax_memory_stats(0)
        >>> if stats["available"]:
        ...     print(f"GPU using {stats['allocated_bytes'] / 1e9:.2f} GB")
    """
    try:
        import jax

        devices = jax.devices()
        if device_index >= len(devices):
            return {
                "available": False,
                "framework": "jax",
                "reason": f"Device index {device_index} exceeds available devices ({len(devices)})",
            }

        device = devices[device_index]
        stats = device.memory_stats()
        if stats is None:
            return {"available": False, "framework": "jax", "reason": JAX_UNTRACKED_MEMORY_REASON}

        bytes_in_use = stats.get("bytes_in_use", 0)
        peak_bytes = stats.get("peak_bytes_in_use", 0)

        return {
            "available": True,
            "framework": "jax",
            # Standardized keys (same as PyTorch)
            "allocated_bytes": bytes_in_use,
            "max_allocated_bytes": peak_bytes,
            # JAX-specific keys (backwards compatibility)
            "bytes_in_use": bytes_in_use,
            "peak_bytes_in_use": peak_bytes,
            "device_kind": device.device_kind,
        }
    except Exception as e:
        return {"available": False, "framework": "jax", "reason": str(e)}
