"""Track GPU allocations across persistent workers.

DeviceManager assigns GPUs and handles memory pressure through least-recently-used
eviction, CPU offloading, and configurable allocation strategies.

Usage::

    # Automatic (default) - DeviceManager handles everything
    with ToolInstance.persist():
        run_esmfold(inputs, config)  # Auto-allocated to cuda:0
        run_evo2_sample(inputs2, config2)  # Auto-allocated to cuda:1 or offloads esmfold

    # Manual device control
    tool = ToolInstance.get("esmfold")
    tool.to("cuda:1")  # Explicitly move to cuda:1

    # Check status
    from proto_tools.utils import DeviceManager

    status = DeviceManager.get_instance().get_device_status()

Configuration
-------------
Configure DeviceManager through environment variables or its Python API.

**Environment Variables:**

- ``BIO_TOOLS_MANAGED_DEVICES``: Comma-separated list of devices for DeviceManager to allocate,
  as ``kind:N`` (``"cuda:0,cuda:1"``, ``"mps:0"``). A bare number means cuda, as in
  CUDA_VISIBLE_DEVICES (``"0,1"`` is ``"cuda:0,cuda:1"``). Indices are **logical** (after
  CUDA_VISIBLE_DEVICES filtering). Default: every visible accelerator of every kind.

- ``BIO_TOOLS_OFFLOAD_STRATEGY``: Eviction strategy when GPUs are full (``"cpu"`` or ``"restart"``).
  The default is ``"restart"``, which frees GPU memory and reloads the evicted worker on its next call.

- ``BIO_TOOLS_ALLOW_MULTI_DEVICE``: Allow multiple tool instances per GPU (``"true"`` or ``"false"``).
  Default: ``"false"`` (one model per GPU). This applies to ``mps:0`` as to a cuda device.

**CUDA_VISIBLE_DEVICES vs BIO_TOOLS_MANAGED_DEVICES:**

These environment variables work at different levels:

- ``CUDA_VISIBLE_DEVICES``: OS/CUDA runtime level - controls which **physical** GPUs are visible
  to CUDA and how they're renumbered. Set by user/cluster scheduler before process starts.
  Example: ``CUDA_VISIBLE_DEVICES="2,3,5"`` makes physical GPUs 2,3,5 visible as cuda:0,1,2.

- ``BIO_TOOLS_MANAGED_DEVICES``: Application level - controls which **logical** GPUs (already filtered
  by CUDA_VISIBLE_DEVICES) DeviceManager will use for auto-allocation. Use this to reserve some GPUs
  for manual allocation while letting DeviceManager manage others.

Example: On an 8-GPU machine, reserve GPUs for bio-tools::

    export CUDA_VISIBLE_DEVICES="2,3,4,5"  # Make physical GPUs 2-5 visible as cuda:0-3
    export BIO_TOOLS_MANAGED_DEVICES="0,1"  # DeviceManager only auto-allocates cuda:0,1
    # Physical GPUs 4,5 (logical cuda:2,3) remain visible but won't be auto-allocated

    # Or equivalently with cuda: prefix:
    export BIO_TOOLS_MANAGED_DEVICES="cuda:0,cuda:1"

If ``BIO_TOOLS_MANAGED_DEVICES`` is not set, DeviceManager auto-allocates from all GPUs
visible via ``CUDA_VISIBLE_DEVICES`` (or all system GPUs if CUDA_VISIBLE_DEVICES is unset).
"""

import logging
import os
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any
from uuid import uuid4

from proto_tools.utils.device import (
    _GPU_DETECT_INTERVAL_S,
    _GPU_DETECT_RETRIES,
    ACCELERATOR_KINDS,
    accelerator_probe,
    forget_libcuda_inventory,
    gpu_detection_may_recover,
    is_accelerator,
    parse_device_string,
    resolve_device,
    visibility_note,
    visible_gpus,
)

logger = logging.getLogger(__name__)

SUPPORTED_DEVICE_PREFIXES = ("cpu", *ACCELERATOR_KINDS)


# ============================================================================
# Configuration
# ============================================================================


class OffloadStrategy(Enum):
    """Strategy for handling device conflicts when all GPUs are occupied."""

    CPU = "cpu"  # Move models to CPU (keeps them warm, uses RAM)
    RESTART = "restart"  # Kill and restart worker (frees all memory)


class AllocationType(Enum):
    """Type of device allocation."""

    PERSISTENT = "persistent"  # Long-lived, evictable via callback
    TRANSIENT = "transient"  # One-shot lease, non-evictable, auto-released


@dataclass
class DeviceAllocation:
    """Tracks device allocation for a tool instance (single or multi-GPU)."""

    toolkit: str
    instance_name: str
    device_ids: list[str]  # Changed from device_id: str for multi-GPU support
    allocated_at: float
    last_used: float
    eviction_callback: Callable[[str], None]  # Called with "cpu" or "shutdown" during eviction
    allocation_type: AllocationType = AllocationType.PERSISTENT

    def age_seconds(self) -> float:
        """Return seconds since last use."""
        return time.time() - self.last_used


# ============================================================================
# DeviceManager Singleton
# ============================================================================


class DeviceManager:
    """Singleton that manages GPU allocation for persistent tool instances.

    Automatically allocates devices when persistent workers are created,
    tracks usage, and evicts least-recently-used tools when devices are full.

    Thread-safe - all public methods are protected by a lock.
    """

    _instance: "DeviceManager | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        """Private constructor - use get_instance() instead."""
        self._allocations: dict[str, DeviceAllocation] = {}
        self._instance_lock = threading.RLock()  # Reentrant lock to allow eviction callbacks to release devices
        self._device_available = threading.Condition(self._instance_lock)

        # Configuration (defaults, can be overridden via configure() or env vars)
        self._managed_devices: list[str] | None = None  # None = auto-detect all
        self._allow_multiple_per_device: bool = False
        self._offload_strategy: OffloadStrategy = OffloadStrategy.RESTART

        # Exclusive_Process hosts: an in-process GPU->GPU move cannot release the old GPU's
        # CUDA context, so every GPU worker is pinned to its lease (see ``pins_gpu_workers``).
        # Read once; nvidia-smi is too slow to ask per dispatch.
        self._exclusive_process: bool = _any_exclusive_mode()
        # Tests turn this off to exercise unpinned, in-process routing on an Exclusive_Process
        # node. Internal only: not a configure() option, env var, or tool config field.
        self._auto_pin_exclusive: bool = True

        # Apply environment variable configuration
        self._apply_env_overrides()

    @property
    def pins_gpu_workers(self) -> bool:
        """Whether every GPU tool's worker is pinned to its leased GPU(s), whatever its spec says.

        True on Exclusive_Process hosts. There a worker that moved between GPUs in-process would
        keep its context on the old GPU, which then refuses every other process, so a device
        change must respawn the worker anyway. Elsewhere, only tools that declare
        ``pin_visible_devices`` are pinned, and the rest move in-process.
        """
        return self._exclusive_process and self._auto_pin_exclusive

    @classmethod
    def get_instance(cls) -> "DeviceManager":
        """Return the singleton DeviceManager instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (for testing only)."""
        with cls._lock:
            cls._instance = None

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_device_id(device_str: str) -> str:
        """Normalize a managed device id to ``kind:N``.

        A bare number is a cuda index, as in CUDA_VISIBLE_DEVICES (``"1"`` becomes ``"cuda:1"``).
        Anything else is returned stripped, and ``_get_available_devices`` validates it.

        Args:
            device_str (str): A device id, e.g. ``"1"``, ``"cuda:1"`` or ``"mps:0"``.

        Returns:
            str: The id in ``kind:N`` form.
        """
        device_str = device_str.strip()
        return f"cuda:{int(device_str)}" if device_str.isdigit() else device_str

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides to configuration."""
        # BIO_TOOLS_MANAGED_DEVICES
        if "BIO_TOOLS_MANAGED_DEVICES" in os.environ:
            devices_str = os.environ["BIO_TOOLS_MANAGED_DEVICES"]
            # Parse and normalize device IDs ("0,1", "cuda:0,cuda:1" or "mps:0")
            raw_devices = [d.strip() for d in devices_str.split(",")]
            self._managed_devices = [self._normalize_device_id(d) for d in raw_devices]
            logger.debug(
                "DeviceManager: Using managed devices from env: %s",
                self._managed_devices,
            )

        # BIO_TOOLS_OFFLOAD_STRATEGY
        if "BIO_TOOLS_OFFLOAD_STRATEGY" in os.environ:
            strategy_str = os.environ["BIO_TOOLS_OFFLOAD_STRATEGY"].lower()
            try:
                self._offload_strategy = OffloadStrategy(strategy_str)
                logger.debug(
                    "DeviceManager: Using offload strategy from env: %s",
                    self._offload_strategy.value,
                )
            except ValueError:
                logger.warning(
                    "Invalid BIO_TOOLS_OFFLOAD_STRATEGY: %r, using default: %s",
                    strategy_str,
                    self._offload_strategy.value,
                )

        # BIO_TOOLS_ALLOW_MULTI_DEVICE
        if "BIO_TOOLS_ALLOW_MULTI_DEVICE" in os.environ:
            val = os.environ["BIO_TOOLS_ALLOW_MULTI_DEVICE"].lower()
            self._allow_multiple_per_device = val in ("true", "1", "yes")
            logger.debug(
                "DeviceManager: Allow multiple per device from env: %s",
                self._allow_multiple_per_device,
            )

        # Auto-escalate CPU -> RESTART under Exclusive_Process GPU mode
        self._escalate_for_exclusive_process()

    def _escalate_for_exclusive_process(self) -> None:
        """Adjust incompatible settings if any GPU is in Exclusive_Process mode.

        Under Exclusive_Process, only one CUDA context per device can exist, so:

        - CPU offload leaves the evicted subprocess holding its CUDA context and
          blocking other processes; auto-switch to RESTART.
        - ``allow_multiple_per_device=True`` is unenforceable at the driver level
          (a second worker's ``.to('cuda')`` raises ``cudaErrorDevicesUnavailable``);
          auto-switch off so ``_resolve_device_conflicts`` evicts the prior worker
          via RESTART before the next one starts.
        """
        if not _any_exclusive_mode():
            return
        if self._offload_strategy == OffloadStrategy.CPU:
            logger.warning(
                "Exclusive_Process GPU: CPU offload unsupported "
                "(evicted subprocess retains the CUDA context); switching to RESTART."
            )
            self._offload_strategy = OffloadStrategy.RESTART
        if self._allow_multiple_per_device:
            logger.warning(
                "Exclusive_Process GPU: cannot share a device "
                "(second CUDA context is rejected); disabling allow_multiple_per_device."
            )
            self._allow_multiple_per_device = False

    def configure(
        self,
        *,
        managed_devices: list[str] | None = None,
        allow_multiple_per_device: bool | None = None,
        offload_strategy: OffloadStrategy | str | None = None,
    ) -> None:
        """Configure DeviceManager behavior.

        Args:
            managed_devices (list[str] | None): List of logical device IDs for
                DeviceManager to allocate from (e.g., ``["cuda:0", "cuda:1"]``).
                These are the logical device IDs **after** CUDA_VISIBLE_DEVICES
                filtering. None means auto-detect all visible GPUs.
            allow_multiple_per_device (bool | None): Whether to allow multiple tool
                instances on the same device. Default: False (one model per GPU).
            offload_strategy (OffloadStrategy | str | None): Strategy for handling
                device conflicts when all GPUs are full: ``"cpu"`` moves the
                least-recently-used model to CPU, ``"restart"`` shuts down its worker.
        """
        with self._instance_lock:
            if managed_devices is not None:
                self._managed_devices = managed_devices
                # Shut down allocations on GPU devices no longer in the pool
                new_pool = set(self._get_available_devices())
                orphaned = [
                    alloc
                    for alloc in list(self._allocations.values())
                    if any(is_accelerator(d) and d not in new_pool for d in alloc.device_ids)
                ]
                for alloc in orphaned:
                    logger.debug(
                        "DeviceManager: Shutting down %s on %s (device removed from pool)",
                        alloc.toolkit,
                        self._device_str(alloc.device_ids),
                    )
                    try:
                        alloc.eviction_callback("shutdown")
                    except Exception as e:
                        logger.warning(
                            "DeviceManager: Error shutting down %s: %s",
                            alloc.instance_name,
                            e,
                        )
                    self._allocations.pop(alloc.instance_name, None)
            if allow_multiple_per_device is not None:
                self._allow_multiple_per_device = allow_multiple_per_device
            if offload_strategy is not None:
                if isinstance(offload_strategy, str):
                    offload_strategy = OffloadStrategy(offload_strategy.lower())
                self._offload_strategy = offload_strategy

            # Auto-escalate CPU -> RESTART under Exclusive_Process GPU mode
            self._escalate_for_exclusive_process()

            logger.debug(
                "DeviceManager configured: managed_devices=%s, allow_multiple_per_device=%s, offload_strategy=%s",
                self._managed_devices or "auto",
                self._allow_multiple_per_device,
                self._offload_strategy.value,
            )

    # ------------------------------------------------------------------
    # Device Discovery
    # ------------------------------------------------------------------

    def _get_available_devices(self, kind: str | None = None) -> list[str]:
        """Return the logical device ids DeviceManager allocates from, for one kind or every kind.

        These are the managed devices when configured (``configure(managed_devices=...)`` or
        ``BIO_TOOLS_MANAGED_DEVICES``), and otherwise every visible device. Indices are visible
        (virtual) ones, numbered as ``CUDA_VISIBLE_DEVICES`` and ``PROTO_HIDDEN_ACCELERATORS``
        leave them, from :func:`visible_gpus`. Display helpers are never read.

        Args:
            kind (str | None): An accelerator kind, or None for every kind.

        Returns:
            list[str]: Device ids, e.g. ``["cuda:0", "cuda:1"]`` or ``["mps:0"]``.

        Raises:
            ValueError: If a managed device names an unknown kind or a device that is not visible.
        """
        if self._managed_devices is None:
            return [str(gpu) for gpu in visible_gpus(kind)]

        visible = {str(gpu) for gpu in visible_gpus()}
        if not visible and self._managed_devices:
            raise ValueError(
                f"BIO_TOOLS_MANAGED_DEVICES specifies {len(self._managed_devices)} devices "
                f"({', '.join(self._managed_devices)}), but no GPUs are available"
            )
        invalid = [device_id for device_id in self._managed_devices if device_id not in visible]
        if invalid:
            raise ValueError(
                f"BIO_TOOLS_MANAGED_DEVICES has invalid device(s): {', '.join(invalid)} "
                f"(visible: {', '.join(sorted(visible))}); format: comma-separated like 'cuda:0,cuda:1' or 'mps:0'"
            )
        return [device_id for device_id in self._managed_devices if kind is None or _kind_of(device_id) == kind]

    # ------------------------------------------------------------------
    # Internal Helpers (deduplication)
    # ------------------------------------------------------------------

    def _resolve_gpu_devices(self, toolkit: str, kind: str) -> list[str]:
        """Return the devices of ``kind`` to allocate from, retrying a transient cold-start miss.

        On a GPU container cold start, nvidia-smi can briefly report 0 GPUs before the driver
        initializes. When none are visible *and* the kind's driver is present (a GPU host, not a
        CPU host), re-poll ``_get_available_devices`` a few times before giving up. The device pool
        is not cached, so each poll queries again. Returns a possibly-empty list; callers raise
        when it stays empty.

        Args:
            toolkit (str): Tool name, for the recovery log line.
            kind (str): The accelerator kind requested.

        Returns:
            list[str]: Device ids of ``kind`` (e.g. ``["cuda:0"]``), or ``[]``.
        """
        devices = self._get_available_devices(kind)
        # No retry for GPUs absent by configuration or a kind with no driver; managed devices fail fast
        if devices or self._managed_devices is not None or not gpu_detection_may_recover(kind):
            return devices
        for attempt in range(1, _GPU_DETECT_RETRIES + 1):
            time.sleep(_GPU_DETECT_INTERVAL_S)
            forget_libcuda_inventory()
            devices = self._get_available_devices(kind)
            if devices:
                logger.warning(
                    "%s: %s detection recovered on retry %d (~%.1fs); the driver transiently "
                    "reported no device (cold-start race)",
                    toolkit,
                    kind,
                    attempt,
                    attempt * _GPU_DETECT_INTERVAL_S,
                )
                return devices
        return devices

    @staticmethod
    def _validate_device(device: str) -> None:
        """Raise ValueError if device string has an unsupported prefix."""
        if not any(device.startswith(p) for p in SUPPORTED_DEVICE_PREFIXES):
            raise ValueError(
                f"Unsupported device '{device}'. Supported prefixes: {', '.join(SUPPORTED_DEVICE_PREFIXES)}"
            )

    @staticmethod
    def _device_str(device_ids: list[str]) -> str:
        """Join device IDs into a comma-separated string."""
        return ",".join(device_ids)

    def _check_existing_allocation(
        self,
        instance_name: str,
        device: str,
    ) -> str | None:
        """Return compatible existing allocation, or None.

        If the instance already has an allocation that is compatible with
        *device*, updates ``last_used`` and returns the device string.
        If the allocation is incompatible, releases it and returns None
        so the caller can proceed with a fresh allocation.

        Args:
            instance_name (str): Unique instance identifier.
            device (str): Requested device string (e.g., ``"cuda"``, ``"cuda:0"``).

        Compatibility rules:

        - ``"cpu"`` — existing must be ``cpu``.
        - ``"cuda"`` / ``"mps"`` (auto single) — any single device of that kind.
        - ``"cudaxN"`` (auto multi) — any N devices of that kind.
        - ``"cuda:0"`` (specific) — exact device match.
        - ``"cuda:0,1"`` / ``"cuda:0,cuda:1"`` (specific multi) — exact
          device list match.
        """
        if instance_name not in self._allocations:
            return None

        existing = self._allocations[instance_name]
        existing_str = self._device_str(existing.device_ids)

        spec = parse_device_string(device)

        if spec.devices is not None:
            # Specific device(s) requested — must match exactly.
            compatible = existing.device_ids == spec.devices
        else:
            # A general request: any allocation of the same kind and count is compatible.
            compatible = len(existing.device_ids) == spec.count and all(
                _kind_of(d) == spec.kind for d in existing.device_ids
            )

        if not compatible:
            logger.info(
                "DeviceManager: Existing allocation for %s (%s) is "
                "incompatible with requested device %s, re-allocating",
                instance_name,
                existing_str,
                device,
            )
            # Release without taking the lock (caller already holds it).
            self._allocations.pop(instance_name, None)
            return None

        existing.last_used = time.time()
        return existing_str

    def _create_allocation(
        self,
        toolkit: str,
        instance_name: str,
        device_ids: list[str],
        eviction_callback: Callable[[str], None],
        allocation_type: AllocationType = AllocationType.PERSISTENT,
    ) -> str:
        """Create a DeviceAllocation record and log it.

        Args:
            toolkit (str): Name of the tool being allocated.
            instance_name (str): Unique instance identifier.
            device_ids (list[str]): List of device IDs to allocate (e.g., ``["cuda:0"]``).
            eviction_callback (Callable[[str], None]): Callback invoked when evicting this allocation.
            allocation_type (AllocationType): Type of allocation (persistent or lease).

        Returns the device string (comma-joined device IDs).
        """
        now = time.time()
        self._allocations[instance_name] = DeviceAllocation(
            toolkit=toolkit,
            instance_name=instance_name,
            device_ids=device_ids,
            allocated_at=now,
            last_used=now,
            eviction_callback=eviction_callback,
            allocation_type=allocation_type,
        )

        device_str = self._device_str(device_ids)
        logger.debug(
            "DeviceManager: Allocated %s [%s] for %s (instance: %s, type: %s)",
            "device" if len(device_ids) == 1 else f"{len(device_ids)} device(s)",
            device_str,
            toolkit,
            instance_name,
            allocation_type.value,
        )
        return device_str

    # ------------------------------------------------------------------
    # Device Query Helpers
    # ------------------------------------------------------------------

    def _get_device_allocations(self, device_id: str) -> list[DeviceAllocation]:
        """Return all allocations using a specific device.

        Searches through all current allocations and returns those that include
        the specified device ID in their device_ids list. This handles both
        single-GPU allocations (where device_ids has one element) and multi-GPU
        allocations (where device_ids has multiple elements).

        Args:
            device_id (str): Device ID to search for (e.g., ``"cuda:0"``, ``"cpu"``).

        Returns:
            list[DeviceAllocation]: List of allocations currently using this device.

        Note:
            When allow_multiple_per_device=False (default), the returned list will
            have at most one element per GPU device.
        """
        return [alloc for alloc in self._allocations.values() if device_id in alloc.device_ids]

    def _get_all_allocated_devices(self) -> set[str]:
        """Return set of all currently allocated device IDs.

        Returns:
            set[str]: Device IDs currently allocated (e.g., {"cuda:0", "cuda:1"}).
        """
        allocated = set()
        for alloc in self._allocations.values():
            allocated.update(alloc.device_ids)
        return allocated

    def _find_n_free_devices(self, n: int, kind: str) -> list[str]:
        """Find N free devices of ``kind``.

        When allow_multiple_per_device=True, prefers free devices but allows
        reusing allocated devices if needed. When False, only returns unallocated devices.

        Args:
            n (int): Number of devices needed.
            kind (str): The accelerator kind.

        Returns:
            list[str]: List of free device IDs (up to N), sorted by device index.
        """
        available = self._get_available_devices(kind)
        all_allocated = self._get_all_allocated_devices()

        # Find free devices first
        free_devices = [dev for dev in available if dev not in all_allocated]

        if self._allow_multiple_per_device and len(free_devices) < n:
            # Reuse allocated devices, prioritizing fewest allocations first
            allocated_devices = [dev for dev in available if dev in all_allocated]
            allocated_devices.sort(key=lambda dev: len(self._get_device_allocations(dev)))
            result = free_devices + allocated_devices
            return result[:n]

        # Either we have enough free devices, or multiple-per-device is disabled
        return sorted(free_devices[:n])

    # ------------------------------------------------------------------
    # Device Eviction (LRU)
    # ------------------------------------------------------------------

    def _ensure_n_free_devices(self, n: int, kind: str, exclude_instance: str | None = None) -> list[str]:
        """Evict LRU allocations to free N devices of ``kind``.

        Strategy:
        1. Start with currently free devices
        2. Sort all allocations by last_used (LRU first)
        3. Evict allocations until we have N free GPU slots
        4. Raise if impossible to free N devices

        Args:
            n (int): Number of devices needed.
            kind (str): The accelerator kind.
            exclude_instance (str | None): Instance to exclude from eviction (for moves).

        Returns:
            list[str]: List of N device IDs (sorted).

        Raises:
            RuntimeError: If cannot free N devices after eviction.
        """
        freed_devices = set(self._find_n_free_devices(n, kind))

        if len(freed_devices) >= n:
            return sorted(freed_devices)[:n]

        # Need to evict - sort PERSISTENT allocations by LRU
        # TRANSIENT allocations (one-shot leases) are never evicted
        evictable_allocs = [
            alloc
            for alloc in self._allocations.values()
            if alloc.allocation_type == AllocationType.PERSISTENT
            and any(_kind_of(d) == kind for d in alloc.device_ids)
            and (exclude_instance is None or alloc.instance_name != exclude_instance)
        ]

        sorted_allocs = sorted(evictable_allocs, key=lambda a: a.last_used)

        for alloc in sorted_allocs:
            if len(freed_devices) >= n:
                break

            # Add this allocation's devices of the kind to the freed pool
            freed_devices.update(d for d in alloc.device_ids if _kind_of(d) == kind)

            self._evict_allocation(alloc)

        if len(freed_devices) < n:
            raise RuntimeError(
                f"Cannot allocate {n} GPUs: only {len(freed_devices)} available "
                f"after LRU eviction. Available: {sorted(freed_devices)}"
            )

        return sorted(freed_devices)[:n]

    def _evict_allocation(self, allocation: DeviceAllocation) -> None:
        """Evict a specific allocation using the configured strategy.

        Calls the allocation's eviction_callback to actually move the model
        or shutdown the worker, then updates bookkeeping.

        Args:
            allocation (DeviceAllocation): The allocation to evict.

        Raises:
            Exception: If CPU strategy callback fails (fatal - GPU remains occupied).
        """
        device_str = self._device_str(allocation.device_ids)
        if self._offload_strategy == OffloadStrategy.CPU:
            logger.info(
                "DeviceManager: Moving %s from %s to CPU (LRU eviction)",
                allocation.toolkit,
                device_str,
            )
            # Call eviction callback to move model to CPU
            # If this fails, we want to know - the GPU is still occupied
            allocation.eviction_callback("cpu")

            # Update allocation record - model is now on CPU
            allocation.device_ids = ["cpu"]
            # Preserve last_used so the next eviction keeps the same LRU ordering.
        else:  # RESTART
            logger.info(
                "DeviceManager: Restarting %s on %s (LRU eviction, strategy: RESTART)",
                allocation.toolkit,
                device_str,
            )
            # Call eviction callback to shutdown worker
            try:
                allocation.eviction_callback("shutdown")
            except Exception as e:
                # Log but don't raise - worker might already be dead, removal is idempotent
                logger.warning(
                    "DeviceManager: Error calling shutdown callback for %s: %s",
                    allocation.instance_name,
                    e,
                )

            # Remove allocation regardless of callback success
            self._allocations.pop(allocation.instance_name, None)

    def _resolve_device_conflicts(
        self,
        requested_devices: list[str],
        exclude_instance: str | None = None,
    ) -> None:
        """Evict conflicting allocations on requested devices if needed.

        No-op when allow_multiple_per_device is True or there are no conflicts.

        Args:
            requested_devices (list[str]): Device IDs to claim (e.g., ``["cuda:0", "cuda:1"]``).
            exclude_instance (str | None): Instance to skip during conflict detection (for moves).

        Raises:
            RuntimeError: If conflicting devices are held by unevictable allocations.
        """
        # Devices may be shared, so there is nothing to evict
        if self._allow_multiple_per_device:
            return

        # Collect devices already held, leaving out the instance being moved
        all_allocated = self._get_all_allocated_devices()
        if exclude_instance:
            excluded_devs = set()
            alloc = self._allocations.get(exclude_instance)
            if alloc:
                excluded_devs = set(alloc.device_ids)
            all_allocated -= excluded_devs

        # Find the requested devices that are already held
        conflicts = [dev for dev in requested_devices if dev in all_allocated]
        if not conflicts:
            return

        # Persistent allocations holding a conflicting device can be evicted
        evictable_conflicts = [
            alloc
            for alloc in self._allocations.values()
            if alloc.instance_name != exclude_instance
            and any(dev in alloc.device_ids for dev in conflicts)
            and alloc.allocation_type == AllocationType.PERSISTENT
        ]

        # Refuse when a conflicting device is held only by a transient (one-shot, non-evictable) lease
        evictable_devices = {dev for alloc in evictable_conflicts for dev in alloc.device_ids}
        unevictable = [dev for dev in conflicts if dev not in evictable_devices]
        if unevictable:
            raise RuntimeError(f"Devices {unevictable} held by transient allocations")

        # Warn if free alternatives exist
        available = self._get_available_devices(_kind_of(requested_devices[0]))
        free_alternatives = [d for d in available if d not in all_allocated]
        if free_alternatives:
            names = [a.instance_name for a in evictable_conflicts]
            logger.warning(
                "Requested devices %s are busy with %s, but %s are free. "
                "Honoring explicit device request and evicting LRU.",
                requested_devices,
                names,
                free_alternatives,
            )

        # Evict the conflicting holders, least recently used first
        for alloc in sorted(evictable_conflicts, key=lambda a: a.last_used):
            self._evict_allocation(alloc)

    # ------------------------------------------------------------------
    # Device Allocation (Internal)
    # ------------------------------------------------------------------

    def _allocate_n_devices(
        self,
        toolkit: str,
        instance_name: str,
        n: int,
        kind: str,
        eviction_callback: Callable[[str], None],
        allocation_type: AllocationType = AllocationType.PERSISTENT,
    ) -> str:
        """Allocate N devices of ``kind`` with LRU eviction if needed.

        Args:
            toolkit (str): Tool requesting devices.
            instance_name (str): Unique instance identifier.
            n (int): Number of devices to allocate.
            kind (str): The accelerator kind.
            eviction_callback (Callable[[str], None]): Callback for eviction
                (receives ``"cpu"`` or ``"shutdown"``).
            allocation_type (AllocationType): Type of allocation (PERSISTENT or TRANSIENT).

        Returns:
            str: Device string (e.g., ``"cuda:0,cuda:1"``).
        """
        # Try to find N free devices
        available = self._find_n_free_devices(n, kind)

        if len(available) < n:
            logger.info("Insufficient free GPUs (%d available, %d needed). Evicting LRU...", len(available), n)
            available = self._ensure_n_free_devices(n, kind)

        return self._create_allocation(
            toolkit,
            instance_name,
            available,
            eviction_callback,
            allocation_type,
        )

    def _allocate_specific_devices(
        self,
        toolkit: str,
        instance_name: str,
        requested_devices: list[str],
        eviction_callback: Callable[[str], None],
        allocation_type: AllocationType = AllocationType.PERSISTENT,
    ) -> str:
        """Allocate specific requested devices.

        Args:
            toolkit (str): Tool requesting devices.
            instance_name (str): Unique instance identifier.
            requested_devices (list[str]): List of device IDs (e.g., ``["cuda:0", "cuda:1"]``).
            eviction_callback (Callable[[str], None]): Callback for eviction
                (receives ``"cpu"`` or ``"shutdown"``).
            allocation_type (AllocationType): Type of allocation (PERSISTENT or TRANSIENT).

        Returns:
            str: Device string (e.g., ``"cuda:0,cuda:1"``).

        Raises:
            RuntimeError: If devices unavailable and multiple-per-device not allowed.
        """
        # Validate devices are in managed pool
        available = self._get_available_devices(_kind_of(requested_devices[0]))
        invalid = [dev for dev in requested_devices if dev not in available]
        if invalid:
            raise RuntimeError(
                f"{toolkit}: requested device(s) {invalid} not in managed pool {available}; "
                f"set BIO_TOOLS_MANAGED_DEVICES to include them or pick from {available}"
            )

        self._resolve_device_conflicts(requested_devices)

        return self._create_allocation(
            toolkit,
            instance_name,
            requested_devices,
            eviction_callback,
            allocation_type,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def request_device(
        self,
        toolkit: str,
        instance_name: str,
        device: str,
        eviction_callback: Callable[[str], None] | None = None,
    ) -> str:
        """Request device(s) for a tool instance.

        Supports single and multi-GPU allocation via device string parsing.
        Allocates devices according to the configured strategy. If all devices
        are occupied, evicts the least recently used tool (LRU) using the
        configured offload strategy.

        Args:
            toolkit (str): Tool name (e.g., ``"esmfold"``, ``"boltz2"``).
            instance_name (str): Unique instance identifier (cache key).
            device (str): Device string (e.g., ``"cpu"``, ``"cuda"``, ``"cudax2"``, ``"cuda:0,1"``, ``"mps"``).
            eviction_callback (Callable[[str], None] | None): Callback invoked when this
                allocation is evicted. Receives ``"cpu"`` or ``"shutdown"``. Required for
                GPU allocations.

        Returns:
            str: Allocated device string (e.g., ``"cuda:0"``).

        Raises:
            ValueError: If eviction_callback is None for a GPU allocation, or ``gpu`` is requested
                and no cuda device is visible (``gpu`` resolves among cuda only).
            RuntimeError: If no device of the requested concrete kind is visible.
        """
        device = resolve_device(device, kinds=("cuda",))
        with self._instance_lock:
            existing = self._check_existing_allocation(
                instance_name,
                device=device,
            )
            if existing is not None:
                return existing
            self._validate_device(device)
            spec = parse_device_string(device)

            # Validate callback — always required since a CPU allocation
            # may later be moved to GPU and need eviction support.
            if eviction_callback is None:
                raise ValueError(
                    f"eviction_callback is required for device allocation "
                    f"(tool: {toolkit}, instance: {instance_name}, device: {device})"
                )

            # Handle CPU allocation
            if spec.devices and spec.devices[0] == "cpu":
                return self._create_allocation(
                    toolkit,
                    instance_name,
                    ["cpu"],
                    eviction_callback,
                )

            # Check the kind's visible devices, retrying a transient cold-start miss first
            if not self._resolve_gpu_devices(toolkit, spec.kind):
                raise _no_device_error(toolkit, device, spec.kind)

            # Explicit device(s) requested
            if spec.devices:
                return self._allocate_specific_devices(toolkit, instance_name, spec.devices, eviction_callback)

            # Auto-allocate N devices of the kind
            return self._allocate_n_devices(toolkit, instance_name, spec.count, spec.kind, eviction_callback)

    def release_device(self, instance_name: str) -> None:
        """Release device(s) allocated to a tool instance.

        Args:
            instance_name (str): Unique instance identifier (cache key).
        """
        with self._instance_lock:
            allocation = self._allocations.pop(instance_name, None)
            if allocation is not None:
                logger.debug(
                    "DeviceManager: Released %s from %s (instance: %s)",
                    self._device_str(allocation.device_ids),
                    allocation.toolkit,
                    instance_name,
                )
                self._device_available.notify_all()

    # ------------------------------------------------------------------
    # Lease API (transient one-shot allocations)
    # ------------------------------------------------------------------

    @contextmanager
    def lease(
        self,
        toolkit: str,
        device: str,
        timeout: float = 300.0,
    ) -> Generator[str, None, None]:
        """Acquire a transient device lease for a one-shot tool call.

        Context manager that allocates a GPU for the duration of the block,
        then automatically releases it on exit (including exceptions).

        Transient leases differ from persistent allocations:
        - They are **never evicted** — persistent allocations are evicted first
        - They **wait** when all GPUs are held by other transient leases
        - They are **auto-released** on context exit

        Non-accelerator devices (cpu) yield immediately with no tracking. ``mps`` is leased like
        a cuda device, so it is exclusive unless ``allow_multiple_per_device`` is set.

        Args:
            toolkit (str): Tool name (for logging and allocation tracking).
            device (str): Device string (e.g., ``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"``).
            timeout (float): Maximum seconds to wait for a GPU to become available.

        Yields:
        ------
        str
            Resolved device string (e.g., "cuda:0").

        Raises:
        ------
        TimeoutError
            If no GPU becomes available within timeout.
        ValueError
            If ``gpu`` is requested and no cuda device is visible (``gpu`` resolves among cuda only).
        RuntimeError
            If no device of the requested concrete kind is visible.
        """
        device = resolve_device(device, kinds=("cuda",))
        self._validate_device(device)

        # Non-accelerator devices: passthrough, no tracking
        if not is_accelerator(device):
            yield device
            return

        lease_id = f"_lease_{toolkit}_{uuid4().hex[:8]}"
        allocated_device = self._acquire_lease(toolkit, lease_id, device, timeout)
        try:
            yield allocated_device
        finally:
            self.release_device(lease_id)

    def _acquire_lease(
        self,
        toolkit: str,
        lease_id: str,
        device: str,
        timeout: float,
    ) -> str:
        """Acquire a GPU lease, waiting if all GPUs are held by transient leases.

        Reuses the existing allocation infrastructure (_allocate_n_devices /
        _allocate_specific_devices) which already handles LRU eviction of
        PERSISTENT allocations. Only waits when all remaining GPU allocations
        are TRANSIENT (non-evictable).

        Args:
            toolkit (str): Tool name for allocation record.
            lease_id (str): Unique lease identifier.
            device (str): Device string (e.g., ``"cuda"``, ``"cuda:0"``, ``"mps"``).
            timeout (float): Maximum seconds to wait.

        Returns:
            str: Resolved device string (e.g., ``"cuda:0"``).
        """
        spec = parse_device_string(device)

        # Fail fast if the kind has no visible device (retry a transient cold-start miss)
        if not self._resolve_gpu_devices(toolkit, spec.kind):
            raise _no_device_error(toolkit, device, spec.kind)

        def noop_callback(action: Any) -> None:  # noqa: ARG001 — required by tool interface
            return None

        deadline = time.monotonic() + timeout

        with self._device_available:
            while True:
                try:
                    if spec.devices:
                        result = self._allocate_specific_devices(
                            toolkit,
                            lease_id,
                            spec.devices,
                            noop_callback,
                            AllocationType.TRANSIENT,
                        )
                    else:
                        result = self._allocate_n_devices(
                            toolkit,
                            lease_id,
                            spec.count,
                            spec.kind,
                            noop_callback,
                            AllocationType.TRANSIENT,
                        )
                    return result

                except RuntimeError:  # noqa: PERF203 -- retry loop
                    # All GPUs occupied by transient leases — wait for release
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for GPU for {toolkit} (waited {timeout:.1f}s, device={device})"
                        ) from None

                    logger.debug(
                        "DeviceManager: Lease %s waiting for GPU (%.1fs remaining)",
                        lease_id,
                        remaining,
                    )
                    self._device_available.wait(timeout=remaining)

    def update_last_used(self, instance_name: str) -> None:
        """Update the last-used timestamp for an allocation.

        Called on every tool dispatch to track recency for LRU eviction.

        Args:
            instance_name (str): Unique instance identifier (cache key).
        """
        with self._instance_lock:
            allocation = self._allocations.get(instance_name)
            if allocation is not None:
                allocation.last_used = time.time()

    def get_device_status(self) -> dict[str, Any]:
        """Return current device allocation status.

        Returns:
            dict[str, Any]: Status dictionary with available_devices (visible ids of every kind),
                allocations, offload_strategy, and allow_multiple_per_device.
        """
        with self._instance_lock:
            allocations_info = {}
            for name, alloc in self._allocations.items():
                allocations_info[name] = {
                    "toolkit": alloc.toolkit,
                    "device_id": self._device_str(alloc.device_ids),  # String for backward compat
                    "device_ids": alloc.device_ids,  # List for multi-GPU
                    "allocated_at": alloc.allocated_at,
                    "last_used": alloc.last_used,
                    "age_seconds": alloc.age_seconds(),
                    "allocation_type": alloc.allocation_type.value,
                }

            return {
                "available_devices": self._get_available_devices(),
                "allocations": allocations_info,
                "offload_strategy": self._offload_strategy.value,
                "allow_multiple_per_device": self._allow_multiple_per_device,
            }

    def get_gpu_memory_used(self, device: str) -> int:
        """Return total GPU memory use in bytes for a logical device.

        Include every process and CUDA context on that GPU. Multiple tool
        instances or external processes may contribute to the total.

        This method takes logical device IDs (e.g., "cuda:0", "mps:0"), and the
        kind's probe maps them to physical indices, respecting CUDA_VISIBLE_DEVICES.

        Args:
            device (str): Logical device ID (e.g., ``"cuda:0"`` or ``"mps:0"``).

        Returns:
            int: Total memory used in bytes across all processes on this GPU, or 0 if
                device is not an accelerator or the query fails.

        Examples:
        >>> # With CUDA_VISIBLE_DEVICES="3,5,7"
        >>> dm = DeviceManager.get_instance()
        >>> mem = dm.get_gpu_memory_used("cuda:0")  # Queries physical GPU 3
        >>> print(f"cuda:0 TOTAL memory: {mem / 1e9:.2f} GB")
        cuda:0 TOTAL memory: 1.23 GB  # Includes all processes

        >>> # If multiple instances share cuda:0, this returns combined memory
        >>> dm.request_device("esm2", "inst1", eviction_callback=lambda x: None)
        >>> dm.request_device("esm2", "inst2", eviction_callback=lambda x: None)
        >>> mem = dm.get_gpu_memory_used("cuda:0")
        >>> # mem includes memory from both inst1 AND inst2 (and any other processes)

        Notes:
        -----
        - Returns TOTAL GPU memory, not per-instance
        - Cannot differentiate memory between processes without tracking PIDs
        - Returns 0 for CPU devices
        - Reads the kind's functional ``memory_used``, never a display helper
        """
        if not is_accelerator(device):
            return 0
        spec = parse_device_string(device)
        if spec.devices is None or spec.count != 1:
            return 0
        return accelerator_probe(spec.kind).memory_used(int(spec.devices[0].partition(":")[2]))

    def get_instance_memory_stats(self, instance_name: str) -> dict[str, Any]:
        """Get per-instance memory statistics from a tool's worker process.

        Queries the ToolInstance for memory usage reported by the framework
        (PyTorch or JAX) running inside the worker subprocess. This provides
        **per-instance** memory usage, unlike ``get_gpu_memory_used()`` which
        reports total GPU memory across all processes.

        Args:
            instance_name (str): Unique instance identifier (cache key). Must be a
                currently allocated instance tracked by DeviceManager.

        Returns:
            dict[str, Any]: Memory statistics dictionary from the worker.

        Examples:
        >>> # Single instance memory
        >>> dm = DeviceManager.get_instance()
        >>> with ToolInstance.persist_tool("esm2", instance_name="esm2_1"):
        ...     result = run_esm2_sample(inputs, config, instance="esm2_1")
        ...     stats = dm.get_instance_memory_stats("esm2_1")
        ...     if stats["available"]:
        ...         print(f"Instance using {stats['allocated_bytes'] / 1e9:.2f} GB")

        >>> # Compare instance vs total GPU memory
        >>> instance_mem = dm.get_instance_memory_stats("esm2_1")
        >>> total_mem = dm.get_gpu_memory_used("cuda:0")
        >>> print(f"Instance: {instance_mem['allocated_bytes'] / 1e9:.2f} GB")
        >>> print(f"Total GPU: {total_mem / 1e9:.2f} GB")

        Notes:
        -----
        - Only works with persistent workers (``ToolInstance.persist_tool()``)
        - Calls through to ``ToolInstance.get_memory_stats()``
        - Per-instance memory ≤ total GPU memory (multiple processes may share GPU)
        """
        from proto_tools.utils.tool_instance import ToolInstance

        with self._instance_lock:
            allocation = self._allocations.get(instance_name)
            if allocation is None:
                return {
                    "available": False,
                    "error": f"Instance '{instance_name}' not found in allocations",
                }
            toolkit = allocation.toolkit

        # Query memory stats outside the lock (may be slow)
        try:
            tool_instance = ToolInstance.get(toolkit, instance_name=instance_name)
            return tool_instance.get_memory_stats()
        except Exception as e:
            logger.error("Failed to get memory stats for %s: %s", instance_name, e)
            return {"available": False, "error": str(e)}

    def move_to_device(
        self,
        instance_name: str,
        target_device: str,
        worker_callback: Any = None,
    ) -> str | None:
        """Move a tool instance to a different device.

        Called by ``ToolInstance._to(device)`` for recovery/user-initiated
        moves. Updates allocation record and invokes worker_callback to send
        the ``to_device`` command to the subprocess.

        Eviction uses ``_evict_allocation()`` for bookkeeping and the eviction
        callback for worker commands. Keeping those moves separate avoids
        lock ordering issues.

        Args:
            instance_name (str): Unique instance identifier (cache key).
            target_device (str): Target device ID (e.g., ``"cuda:1"``, ``"cpu"``) or
                generic (``"cuda"``, ``"mps"``, ``"cudax2"``).

            worker_callback (Any): Callback invoked when a worker needs to be moved to a different device.

        Returns:
            str | None: The resolved device string, or None if the instance is not allocated.
        """
        target_device = resolve_device(target_device, kinds=("cuda",))
        self._validate_device(target_device)

        with self._instance_lock:
            allocation = self._allocations.get(instance_name)
            if allocation is None:
                logger.warning(
                    "DeviceManager: Cannot move %s to %s - not allocated",
                    instance_name,
                    target_device,
                )
                return None

            spec = parse_device_string(target_device)
            if target_device == "cpu":
                resolved_devices = ["cpu"]
            elif spec.devices is None and spec.count == 1:
                # A generic single device (e.g. "cuda" → "cuda:0", "mps" → "mps:0")
                try:
                    resolved_devices = self._ensure_n_free_devices(1, spec.kind, exclude_instance=instance_name)
                except RuntimeError:
                    resolved_devices = ["cpu"]
            else:
                if spec.devices:
                    # Explicit devices (e.g., "cuda:2,3" → ["cuda:2", "cuda:3"])
                    resolved_devices = spec.devices
                    self._resolve_device_conflicts(
                        resolved_devices,
                        exclude_instance=instance_name,
                    )
                else:
                    # Auto-allocate N devices (e.g., "cudax2" → ["cuda:0", "cuda:1"]).
                    # Release current allocation first so those devices are
                    # available for reallocation.
                    allocation.device_ids = ["cpu"]
                    try:
                        resolved_devices = self._ensure_n_free_devices(spec.count, spec.kind)
                    except RuntimeError:
                        resolved_devices = ["cpu"]

            resolved_device = self._device_str(resolved_devices)
            old_devices = allocation.device_ids
            old_device_str = self._device_str(old_devices)

            if old_devices == resolved_devices:
                logger.debug(
                    "DeviceManager: %s already on %s, skipping move",
                    instance_name,
                    resolved_device,
                )
                return resolved_device

            # Update allocation
            allocation.device_ids = resolved_devices
            allocation.last_used = time.time()

            logger.info(
                "Moving %s from %s to %s",
                instance_name,
                old_device_str,
                resolved_device,
            )

            # Invoke worker callback to actually move the model
            if worker_callback is not None:
                worker_callback(resolved_device)

            return resolved_device


def _kind_of(device_id: str) -> str:
    """Return a device id's kind, e.g. ``"mps"`` for ``"mps:0"``."""
    return device_id.partition(":")[0]


def _any_exclusive_mode() -> bool:
    """Return whether any accelerator kind admits only one process per device (cuda Exclusive_Process)."""
    return any(accelerator_probe(kind).exclusive_mode() for kind in ACCELERATOR_KINDS)


def _no_device_error(toolkit: str, device: str, kind: str) -> RuntimeError:
    """Return the error for a request of ``kind`` when no device of it is visible."""
    hint = "; check nvidia-smi" if kind == "cuda" else ""
    note = visibility_note((kind,)) or f"this machine has no {kind} device"
    return RuntimeError(
        f"{toolkit}: requested {device!r} but no GPUs visible ({note}{hint}); set device='cpu' to run on CPU"
    )
