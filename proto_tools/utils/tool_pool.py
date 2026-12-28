"""Run list-input tools in parallel across devices.

ToolPool intercepts ``@tool`` calls and divides input items among persistent
workers on different devices. Cost-aware LPT scheduling balances the work,
ThreadPoolExecutor runs the workers concurrently, and results are restored
to the original input order.
"""

import contextlib
import contextvars
import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from proto_tools.backends import REFERENCE
from proto_tools.utils.base_config import RANDOM_SEED_UPPER_BOUND
from proto_tools.utils.device import (
    ACCELERATOR_KINDS,
    device_shortfall,
    parse_device_string,
    resolve_device,
    visibility_note,
    visible_gpus,
)
from proto_tools.utils.fanout import (
    DeviceCapability,
    FailedItem,
    WorkerAssignment,
    WorkItem,
    derive_chunk_seed,
    is_fatal_dispatch_error,
    item_costs,
    lpt_schedule,
    merge_piece_outputs,
    on_partial_failure,
)
from proto_tools.utils.tool_instance import ToolInstance, _persist_mode

# Type alias for the ``gpus`` argument on ToolPool.
GpuSpec = int | list[str] | Literal["all"]

# Conservative default; pass ``ToolPool(cpus=N)`` to override.
_DEFAULT_CPU_CAP = 4


def _detect_cpus() -> int:
    """Return the number of CPUs this process can use (always ``>= 1``).

    Use ``os.sched_getaffinity(0)`` on Linux to respect cores allocated by
    Slurm or Kubernetes. Fall back to ``os.cpu_count()`` when affinity queries
    are unavailable, such as on macOS and Windows. Return at least 1 because
    pool scheduling and the ``uses_cpu(n)`` test marker require a positive count.
    """
    try:
        return len(os.sched_getaffinity(0)) or 1
    except AttributeError:
        return os.cpu_count() or 1


logger = logging.getLogger(__name__)


# ============================================================================
# Error types
# ============================================================================


class PartialFailureError(RuntimeError):
    """Report failed worker partitions while preserving successful results.

    Attributes:
        succeeded: List of ``(original_index, output_item)`` tuples from
            partitions that completed successfully.
        failed: List of dicts describing each failure, with keys
            ``device_id``, ``indices`` (list of original item indices),
            and ``exception`` (the original exception object).
    """

    def __init__(
        self,
        message: str,
        succeeded: list[tuple[int, Any]],
        failed: list[dict[str, Any]],
    ):
        """Initialize PartialFailureError."""
        super().__init__(message)
        self.succeeded = succeeded
        self.failed = failed


# ============================================================================
# ContextVars for pool state
# ============================================================================

_active_pool: ContextVar["ToolPool | None"] = ContextVar("_active_pool", default=None)
_pool_executing: ContextVar[bool] = ContextVar("_pool_executing", default=False)


def get_active_pool() -> "ToolPool | None":
    """Return the active ToolPool, or None if no pool is active."""
    return _active_pool.get()


def is_pool_executing() -> bool:
    """Return True if we're inside a pool worker thread (prevents recursion)."""
    return _pool_executing.get()


# ============================================================================
# Data classes
# ============================================================================


@dataclass
class WorkerSlot:
    """Layout for one parallel worker invocation in a dispatch.

    Captures everything that varies per worker — what to call its cache key,
    what to set ``config.device`` to inside its partition, and any per-worker
    env vars to inject into its subprocess. Both GPU and CPU fan-out paths
    produce a list of WorkerSlots so the rest of ``_parallel_dispatch`` can
    treat them uniformly.

    Attributes:
        device_id (str): Human-readable label used for logging and partial-
            failure messages. ``"cuda:0,cuda:1"`` for GPU groups,
            ``"cpu#0"`` / ``"cpu#1"`` / ... for CPU workers.
        worker_name (str): ``ToolInstance`` cache key. Stable across
            dispatches within the pool so workers stay warm.
        device_override (str): Value to set on ``config.device`` for this
            worker's partition (e.g. ``"cuda:0,cuda:1"`` or ``"cpu"``).
        env_overrides (dict[str, str] | None): Per-worker subprocess env vars
            (e.g. ``OMP_NUM_THREADS`` for CPU workers). Forwarded to
            ``ToolInstance.get(env_overrides=...)`` before the partition runs.
    """

    device_id: str
    worker_name: str
    device_override: str
    env_overrides: dict[str, str] | None = None


def _devices_of_kind(devices: list[str], device: str) -> list[str]:
    """Return the pool devices of the accelerator kind ``device`` resolved to; all of them for any other device."""
    kind = parse_device_string(device).kind
    return [d for d in devices if parse_device_string(d).kind == kind] if kind in ACCELERATOR_KINDS else list(devices)


def _compute_worker_layout(
    worker_prefix: str,
    config: Any,
    gpu_devices: list[str],
    cpus_budget: int,
) -> list[WorkerSlot]:
    """Compute the worker layout for one dispatch.

    Returns the list of worker slots to fan out across:

    - **GPU mode** (``gpus_per_instance > 0``): groups ``gpu_devices`` into
      slots of ``gpus_per_instance`` (e.g. 4 GPUs with gpi=2 → 2 slots).
      Trailing devices that don't form a complete group are logged and
      dropped, except when no complete group fits at all (1 GPU with gpi=2)
      in which case all remaining devices form a single slot.
    - **CPU fan-out mode** (``gpus_per_instance == 0`` and the tool has
      explicitly opted in via ``cpus_per_instance == N`` for some positive
      int): produces ``max(1, cpus_budget // cpus_per_instance)`` slots,
      each pinned to ``device="cpu"`` with
      ``OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS`` set to ``cpus_per_instance``
      to prevent oversubscription. PyRosetta is the canonical opt-in.
    - **Short-circuit** (``gpus_per_instance == 0`` and
      ``cpus_per_instance is None`` — the default for any ``BaseConfig``
      subclass that doesn't override): returns an empty list. The caller
      runs a single direct call; the tool stays off the pool's CPU
      scheduler (the default for every CPU tool unless it explicitly opts in).

    Args:
        worker_prefix (str): Prefix of every worker name: the tool registry key, plus
            ``__<backend>`` for a backend with its own folder.
        config (Any): Tool config — read for ``gpus_per_instance`` and
            ``cpus_per_instance``.
        gpu_devices (list[str]): Resolved GPU device strings from the pool.
        cpus_budget (int): Total CPU budget the pool has to spend.

    Returns:
        list[WorkerSlot]: One slot per planned worker; empty list signals
            short-circuit to a single direct call.
    """
    gpi = config.gpus_per_instance

    if gpi > 0:
        slots: list[WorkerSlot] = []
        for i in range(0, len(gpu_devices), gpi):
            group = gpu_devices[i : i + gpi]
            if len(group) == gpi:
                device_str = ",".join(group)
                slots.append(
                    WorkerSlot(
                        device_id=device_str,
                        worker_name=f"{worker_prefix}-pool-{device_str.replace(':', '_').replace(',', '_')}",
                        device_override=device_str,
                    )
                )
        leftover = len(gpu_devices) - len(slots) * gpi
        if leftover > 0:
            logger.warning(
                "ToolPool: %d device(s) unused (gpus_per_instance=%d, total=%d)",
                leftover,
                gpi,
                len(gpu_devices),
            )
        # Edge case: not enough devices for even one full group → use what we have
        if gpu_devices and not slots:
            device_str = ",".join(gpu_devices)
            slots.append(
                WorkerSlot(
                    device_id=device_str,
                    worker_name=f"{worker_prefix}-pool-{device_str.replace(':', '_').replace(',', '_')}",
                    device_override=device_str,
                )
            )
        return slots

    # gpi == 0: CPU mode
    cpi = config.cpus_per_instance
    if cpi is None:
        # Short-circuit — tool wants single direct call.
        return []

    n_workers = max(1, cpus_budget // cpi)
    cpu_thread_env = {
        "OMP_NUM_THREADS": str(cpi),
        "MKL_NUM_THREADS": str(cpi),
        "OPENBLAS_NUM_THREADS": str(cpi),
        "NUMEXPR_NUM_THREADS": str(cpi),
    }
    return [
        WorkerSlot(
            device_id=f"cpu#{i}",
            worker_name=f"{worker_prefix}-pool-cpu-{i}",
            device_override="cpu",
            env_overrides=cpu_thread_env,
        )
        for i in range(n_workers)
    ]


# ============================================================================
# LPT Scheduling
# ============================================================================


def _build_dispatch_stats(
    total_items: int,
    local_items: int,
    local_devices: int,
) -> dict[str, Any]:
    """Build dispatch stats dict for output metadata."""
    return {
        "total_items": total_items,
        "local_items": local_items,
        "local_devices": local_devices,
    }


# ============================================================================
# ToolPool
# ============================================================================


class ToolPool:
    """Parallel fan-out across devices for list-input tools.

    Usage::

        # Default: all visible GPUs, modest CPU cap (min(_detect_cpus(), 4))
        with ToolPool():
            result = run_boltz2(inputs, config)

        # CPU-only fan-out (e.g. PyRosetta on a CPU node)
        with ToolPool(gpus=0, cpus=16):
            result = run_pyrosetta_relax(inputs, config)

        # Specific GPUs by name
        with ToolPool(gpus=["cuda:0", "cuda:1", "cuda:2", "cuda:3"]):
            result = run_esmfold(ESMFoldInput(complexes=all_100), ESMFoldConfig())

        # Take the first N visible GPUs
        with ToolPool(gpus=2):
            result = run_boltz2(inputs, config)

    The pool intercepts ``@tool``-decorated function calls transparently.
    Only tools that declare ``iterable_input_fields`` / ``iterable_output_field``
    on their ``@tool()`` decorator are parallelized; other tools pass through
    to normal single-worker execution (but still benefit from persistence).

    Multi-GPU tools override ``BaseConfig.gpus_per_instance`` (a
    ``@property``, not a field) to tell the pool how many GPUs each worker
    needs.  The pool groups its device list into slots of that size, e.g.
    4 GPUs with ``gpus_per_instance == 2`` yields 2 workers on
    ``cuda:0,cuda:1`` and ``cuda:2,cuda:3``.

    CPU-bound tools default to ``cpus_per_instance == None`` — the pool
    dispatches a single direct call and ``pool.cpus`` is ignored. Tools
    where per-call work is heavy enough to amortize subprocess startup
    (PyRosetta is the canonical case) opt in by overriding to a positive
    integer; the pool then spawns ``max(1, pool.cpus // cpus_per_instance)``
    worker subprocesses for them.
    """

    def __init__(
        self,
        gpus: GpuSpec = "all",
        cpus: int | None = None,
    ):
        """Initialize a ToolPool with the given GPU and CPU resource budget.

        Args:
            gpus (GpuSpec): GPUs available to the pool. Accepts:

                - ``"all"`` (default): every visible GPU, of every kind.
                - ``int N``: the first N visible GPUs of each kind present (errors if no kind
                  has N).
                - ``list[str]``: explicit device strings (e.g.
                  ``["cuda:0", "cuda:2"]`` or ``["mps:0"]``); validated against the visible set.
                - ``0``: explicit CPU-only mode; no GPU detection runs.

                A dispatch uses only the devices of the kind its config resolved to, so an Apple
                silicon pool holds at most ``mps:0``.
            cpus (int | None): Total CPU budget for CPU fan-out. ``None`` (default)
                resolves to ``min(_detect_cpus(), 4)`` — a conservative cap that
                won't blow up memory on many-core nodes. Pass an explicit integer
                for full control. Must be ``>= 1``.
        """
        if cpus is not None and cpus < 1:
            raise ValueError(f"cpus must be >= 1, got {cpus}")
        self._gpus_arg: GpuSpec = gpus
        self.cpus: int = cpus if cpus is not None else min(_detect_cpus(), _DEFAULT_CPU_CAP)
        self._persist_ctx: contextlib.AbstractContextManager[None] | None = None
        self._token: contextvars.Token[ToolPool | None] | None = None

    def _resolve_gpus(self) -> list[str]:
        """Resolve ``gpus_arg`` to a concrete list of device strings, from the visible devices of each kind."""
        gpus = self._gpus_arg
        if isinstance(gpus, list):
            devices = [resolve_device(d, kinds=ACCELERATOR_KINDS) for d in gpus]
            for entry in devices:
                spec = parse_device_string(entry)
                if spec.kind not in ACCELERATOR_KINDS:
                    raise ValueError(f"ToolPool gpus lists {entry!r}, which is not a GPU")
                visible = len(visible_gpus(spec.kind))
                # An auto entry names no index, so only its count is checked
                if spec.devices is None and spec.count > visible:
                    raise RuntimeError(
                        f"ToolPool gpus lists {entry!r} but only {visible} are visible "
                        f"({visibility_note((spec.kind,)) or 'no visibility setting'})"
                    )
                if (shortfall := device_shortfall(entry, visible)) is not None:
                    raise ValueError(f"ToolPool gpus lists {entry!r}: {shortfall}")
            return devices
        if gpus == "all":
            return [str(gpu) for gpu in visible_gpus()]
        if isinstance(gpus, int):
            if gpus < 0:
                raise ValueError(f"gpus must be >= 0, got {gpus}")
            if gpus == 0:
                return []
            by_kind = [ids for kind in ACCELERATOR_KINDS if (ids := [str(gpu) for gpu in visible_gpus(kind)])]
            visible = max((len(ids) for ids in by_kind), default=0)
            if gpus > visible:
                raise RuntimeError(
                    f"ToolPool requested gpus={gpus} but only {visible} are visible "
                    f"({visibility_note(ACCELERATOR_KINDS) or 'no visibility setting'})"
                )
            return [device for ids in by_kind for device in ids[:gpus]]
        raise TypeError(f"gpus must be 'all', a non-negative int, or a list of device strings; got {gpus!r}")

    def __enter__(self) -> "ToolPool":
        if _active_pool.get() is not None:
            raise RuntimeError("ToolPool contexts cannot be nested")

        # Resolve gpus
        self._gpu_devices: list[str] = self._resolve_gpus()

        if not self._gpu_devices and self.cpus == 1:
            logger.warning(
                "ToolPool entering with no GPUs and cpus=1 — pool will short-circuit "
                "every dispatch to a single direct call (no parallelism). Set gpus= "
                "or cpus= explicitly to enable fan-out."
            )

        logger.info(
            "ToolPool entering: gpus=%s cpus=%d",
            self._gpu_devices,
            self.cpus,
        )

        # Enter persistence context for local workers
        self._persist_ctx = ToolInstance.persist()
        self._persist_ctx.__enter__()

        # Set ourselves as the active pool
        self._token = _active_pool.set(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        # Clear active pool
        assert self._token is not None
        _active_pool.reset(self._token)
        self._token = None

        # Exit persistence context
        if self._persist_ctx is not None:
            self._persist_ctx.__exit__(exc_type, exc_val, exc_tb)
            self._persist_ctx = None

        logger.info("ToolPool exited")
        return False

    def _parallel_dispatch(
        self,
        tool_key: str,
        func: Callable[..., Any],
        inputs: Any,
        config: Any,
    ) -> Any:
        """Partition items across devices, execute in parallel, reassemble.

        Called by the @tool wrapper when a pool is active. ``func`` is the
        raw tool function (caching is handled by the @tool wrapper, not
        within each partition).

        Args:
            tool_key (str): Tool registry key.
            func (Callable[..., Any]): The raw tool function to execute.
            inputs (Any): Tool input model containing the iterable field.
            config (Any): Tool configuration.
        """
        from proto_tools.tools.tool_registry import ToolRegistry

        # Look up ToolSpec
        spec = ToolRegistry.get(tool_key)
        # Caller (@tool wrapper) only routes here when both fields are set.
        assert spec.iterable_input_fields is not None
        assert spec.iterable_output_field is not None
        primary_input_field: str = spec.iterable_input_fields[0]
        iterable_output_field: str = spec.iterable_output_field

        # Parallel iterable group (primary + aligned siblings, e.g. complexes + msas):
        # slice every present field together so siblings stay aligned per partition.
        active_iter_fields: list[str] = [f for f in spec.iterable_input_fields if getattr(inputs, f, None) is not None]

        # Extract items (primary field defines the per-item count / cost)
        items = list(getattr(inputs, primary_input_field))
        n_items = len(items)

        # Single-item / empty: no collision risk, skip pool overhead.
        if n_items <= 1:
            token = _pool_executing.set(True)
            try:
                return func(inputs, config)
            finally:
                _pool_executing.reset(token)

        # Build the worker layout. Empty list = tool didn't opt in to fan-out
        # (gpus_per_instance==0 and cpus_per_instance is None) → single direct call.
        # A backend with its own folder runs its own workers, so its slots get their own names.
        backend = ToolInstance._env_backend(spec.toolkit_dir.name, config.backend or REFERENCE)
        worker_prefix = tool_key if backend == REFERENCE else f"{tool_key}__{backend}"
        slots = _compute_worker_layout(
            worker_prefix, config, _devices_of_kind(self._gpu_devices, config.device), self.cpus
        )

        if not slots:
            token = _pool_executing.set(True)
            try:
                return func(inputs, config)
            finally:
                _pool_executing.reset(token)

        # Through the shared helper, so a remote device and the pool value an item identically.
        work_items = [
            WorkItem(original_index=i, item=item, cost=cost)
            for i, (item, cost) in enumerate(zip(items, item_costs(type(inputs), items), strict=True))
        ]

        # Build DeviceCapability list (one per slot — labels carry across to LPT)
        capabilities = [DeviceCapability(device_id=slot.device_id) for slot in slots]
        slot_by_device_id = {slot.device_id: slot for slot in slots}

        logger.info(
            "ToolPool dispatching %s: %d items across %d worker slot(s) (gpus_per_instance=%d, cpus_per_instance=%s)",
            tool_key,
            n_items,
            len(slots),
            config.gpus_per_instance,
            config.cpus_per_instance,
        )

        # Execute local partitions via LPT
        all_indexed: list[tuple[int, Any]] = []
        all_results: list[Any] = []
        all_warnings: list[str] = []
        all_errors: list[str] = []
        last_result = None
        output_model = spec.output_model

        if work_items:
            assignments = lpt_schedule(work_items, capabilities)
            active_assignments = [a for a in assignments if a.items]

            def _run_local_partition(assignment: WorkerAssignment) -> tuple[list[tuple[int, Any]], Any]:
                """Run a single partition on a local worker."""
                pool_token = _pool_executing.set(True)
                # A ToolPool is inherently a persist context: partition workers are
                # named per-slot and must be reusable across dispatch calls. Force
                # _persist_mode on for this partition's execution so the
                # named-instance kwarg passed to ``func`` auto-creates under its
                # key (idempotent if the caller already entered ``with pool:``).
                persist_token = _persist_mode.set(True)
                try:
                    slot = slot_by_device_id[assignment.device.device_id]
                    # Pre-create the ToolInstance with this slot's env_overrides so
                    # the worker subprocess inherits OMP/MKL pinning before its
                    # first request. Idempotent: if the slot already created it
                    # earlier, the cached instance is returned and env stays put.
                    if slot.env_overrides is not None:
                        ToolInstance.get(
                            tool_key,
                            backend=backend,
                            instance_name=slot.worker_name,
                            env_overrides=slot.env_overrides,
                        )

                    partition_indices = [wi.original_index for wi in assignment.items]
                    partition_input = inputs.model_copy(
                        update={f: [getattr(inputs, f)[idx] for idx in partition_indices] for f in active_iter_fields}
                    )

                    # A stochastic tool seeds once per execution, so partitions sharing one seed
                    # would draw identically at matching positions. Rebase on the partition's
                    # first item, which is unique across partitions since they are disjoint.
                    updates: dict[str, Any] = {"device": slot.device_override}
                    if spec.stochastic and config.seed is not None:
                        updates["seed"] = derive_chunk_seed(config.seed, partition_indices[0], RANDOM_SEED_UPPER_BOUND)
                    config_copy = config.model_copy(update=updates)
                    result = func(partition_input, config_copy, instance=slot.worker_name)

                    output_items = getattr(result, iterable_output_field, [])
                    if len(output_items) != len(assignment.items):
                        input_indices = [wi.original_index for wi in assignment.items]
                        raise RuntimeError(
                            f"ToolPool: {tool_key} on {slot.device_id} returned {len(output_items)} "
                            f"{iterable_output_field} but expected {len(assignment.items)} "
                            f"(input indices {input_indices})"
                        )
                    indexed = [
                        (wi.original_index, item) for wi, item in zip(assignment.items, output_items, strict=False)
                    ]
                    return indexed, result
                finally:
                    _persist_mode.reset(persist_token)
                    _pool_executing.reset(pool_token)

            failed: list[dict[str, Any]] = []

            with ThreadPoolExecutor(max_workers=len(active_assignments)) as executor:
                contexts = [contextvars.copy_context() for _ in active_assignments]
                futures = [
                    executor.submit(ctx.run, _run_local_partition, a)
                    for ctx, a in zip(contexts, active_assignments, strict=False)
                ]
                for future, assignment in zip(futures, active_assignments, strict=False):
                    try:
                        indexed, result = future.result()
                    except Exception as e:
                        if is_fatal_dispatch_error(e):
                            raise
                        indices = [wi.original_index for wi in assignment.items]
                        logger.error(
                            "ToolPool partition failed on device %s (%d items, indices %s): %s",
                            assignment.device.device_id,
                            len(assignment.items),
                            indices,
                            e,
                        )
                        failed.append(
                            {
                                "device_id": assignment.device.device_id,
                                "indices": indices,
                                "exception": e,
                            }
                        )
                        continue
                    all_indexed.extend(indexed)
                    all_results.append(result)
                    all_warnings.extend(getattr(result, "warnings", []))
                    all_errors.extend(getattr(result, "errors", []))
                    last_result = result

            if failed:
                n_failed = sum(len(f["indices"]) for f in failed)
                n_ok = len(all_indexed)
                first_exc = failed[0]["exception"]
                first_msg = str(first_exc).splitlines()[0] if str(first_exc) else "<no message>"
                if len(first_msg) > 200:
                    first_msg = first_msg[:200] + "..."
                summary = (
                    f"ToolPool: {len(failed)}/{len(active_assignments)} partition(s) failed "
                    f"({n_failed} items lost, {n_ok} succeeded); "
                    f"first failure: {type(first_exc).__name__}: {first_msg}"
                )
                # A partition is one execution of a split batch, exactly as a remote chunk is, so
                # the caller's choice has to mean the same thing on both paths.
                if on_partial_failure() == "return_partial" and all_results:
                    logger.warning(summary)
                    all_errors = [*all_errors, summary]
                    all_indexed.extend(
                        (index, FailedItem(error=f"{type(f['exception']).__name__}: {f['exception']}"))
                        for f in failed
                        for index in f["indices"]
                    )
                else:
                    raise PartialFailureError(
                        summary,
                        succeeded=list(all_indexed),
                        failed=failed,
                    )

        # Reassemble in original order
        all_indexed.sort(key=lambda x: x[0])
        merged_items = [item for _, item in all_indexed]

        metadata = dict(last_result.metadata) if last_result else {}
        metadata["dispatch_stats"] = _build_dispatch_stats(
            n_items,
            len(work_items),
            len(capabilities),
        )

        if last_result is not None:
            merged = merge_piece_outputs(
                tool_key,
                "ToolPool",
                iterable_output_field,
                all_results,
                merged_items,
                extra_updates={"metadata": metadata},
            )
            # The pool collects warnings and errors across partitions itself, including any
            # raised outside a partition's own output.
            return merged.model_copy(update={"warnings": all_warnings, "errors": all_errors})
        updates: dict[str, Any] = {
            iterable_output_field: merged_items,
            "warnings": all_warnings,
            "errors": all_errors,
            "metadata": metadata,
        }
        return output_model.model_construct(**updates)
