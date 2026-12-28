"""Run tools in isolated subprocesses and optionally keep workers alive across calls.

By default, ``dispatch()`` starts a subprocess for one call and shuts it down
afterward, releasing its GPU memory. To reuse a worker, use ``persist()`` to
cache all tools in a block, ``persist_tool()`` for a specific tool, or ``get()``
for a worker whose lifetime you manage yourself.

``config.device`` reaches the worker through ``input_dict["device"]``.
ToolInstance restarts persistent workers when a ``reload_on_change`` config
field, such as the model checkpoint, differs from the value the live worker was
spawned with. Tools of one toolkit share that worker and may declare different
reload fields; a field listed in ``_SHARED_RELOAD_FIELDS`` may be left
undeclared without replacing the worker (see ``_reload_changes``). Standalone
scripts should leave these checks to ToolInstance. Mark every config field
that affects model initialization with ``reload_on_change=True``.

An instance runs one backend of its toolkit. A backend with its own
``standalone_<backend>/`` folder gets its own worker, environment and cache
key, ``<toolkit>__<backend>``. Any other backend runs the reference instance,
keyed by the toolkit alone. ``dispatch()`` reads the backend from
``config.backend``, which the ``@tool`` wrapper resolves for each call.

Usage::

    # Default - safe, no leak (device comes from config → input_dict)
    result = ToolInstance.dispatch("esm2", {"device": "gpu", ...})

    # Auto-persist everything (recommended) - all tools auto-cached
    with ToolInstance.persist():
        run_esmfold(inputs, config)       # auto-cached on first call
        run_esm2_score(inputs2, config2)  # also auto-cached
        run_esmfold(inputs3, config)      # reuses cached worker
    # everything cleaned up on exit

    # Tool-specific persistence - named instances / multi-GPU
    with ToolInstance.persist_tool("esmfold"):
        for i in range(500):
            output = run_esmfold(inputs, config)  # reuses worker

    # Manual persistence - power user
    tool = ToolInstance.get("esmfold")
    output = run_esmfold(inputs, config)
    tool.shutdown()  # also evicts from cache

    # Cache-isolated scope (for test fixtures, batch jobs, etc.)
    with ToolInstance.scope():
        tool = ToolInstance.get("esm2")
        result = tool.run(...)
    # worker killed, previous cache restored
"""

import atexit
import collections
import contextvars
import datetime
import errno
import hashlib
import importlib
import itertools
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import warnings
from collections.abc import Callable, Generator, Mapping
from collections.abc import Set as AbstractSet
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from proto_tools.backends import (
    REFERENCE,
    backend_names,
    canonical_backend,
    invalid_backend_reason,
    standalone_dir_name,
)
from proto_tools.utils.base_config import DEFAULT_TIMEOUT, BaseConfig
from proto_tools.utils.dependency_caps import write_env_caps
from proto_tools.utils.device import ACCELERATOR_KINDS, is_accelerator, parse_device_string, resolve_device
from proto_tools.utils.device_manager import DeviceManager
from proto_tools.utils.download_progress import ProgressDeadline
from proto_tools.utils.env_warmup import warm_environment
from proto_tools.utils.logging_config import verbose_level_from_env
from proto_tools.utils.persistent_worker import (
    PersistentWorker,
    _apply_verbose_to_console_handlers,
    _build_subprocess_env,
    _download_dirs,
    _drain_subprocess_stderr,
    _parse_env_vars_file,
    _stderr_buffer_lines,
)
from proto_tools.utils.platforms import (
    PLATFORMS_FILE,
    build_note,
    incompatible_here,
    strict_platforms,
    toolkit_platforms_dir,
    unverified_platform_warning,
)
from proto_tools.utils.progress import get_current_tool_function, has_active_progress_bar, progress_bar, set_substatus
from proto_tools.utils.tool_io import MissingAssetError
from proto_tools.utils.weights_manifest import RECORD_ENV_VAR, RECORD_NAME, weights_problem, write_manifest

if TYPE_CHECKING:
    from proto_tools.tools.tool_registry import ToolSpec

logger = logging.getLogger(__name__)

# Seconds to wait for a worker to complete a to_device move.
DEVICE_MOVE_TIMEOUT = 200

# conda corrupts relocated binaries past its 255-byte prefix; cap the envs root.
MAX_TOOL_ENVS_ROOT_LEN = 200
# The full env prefix (root + the per-env leaf) must also stay within the same
# 255-byte limit. The root cap above leaves headroom for typical leaves; this
# guards the actual prefix length, which longer env names (e.g. overrides) grow.
MAX_ENV_PREFIX_LEN = 255

# uv installed into every tool env at creation.
UV_VERSION = "0.12.19"

# Seconds to wait for another process to finish building the same env.
ENV_BUILD_LOCK_TIMEOUT = 60 * 60

# ============================================================================
# Singleton registry
# ============================================================================
_lock = threading.Lock()  # protects _instances dict
# Numbers the DeviceManager allocations of instances that have no cache key (see _device_manager_name).
_uncached_allocation_ids = itertools.count(1)
_instances: dict[str, "ToolInstance"] = {}

_scope_override: contextvars.ContextVar[dict[str, "ToolInstance"] | None] = contextvars.ContextVar(
    "_scope_override", default=None
)
_persist_mode: contextvars.ContextVar[bool] = contextvars.ContextVar("_persist_mode", default=False)

# Set by the ``@tool()`` wrapper around each dispatch so ``ToolInstance`` can
# read flags such as ``gpu_only`` without passing ``ToolSpec`` through each
# call site. The mapping contains {"key": str, "gpu_only": bool,
# "pin_visible_devices": bool, "uses_gpu": bool}.
_current_tool_invocation: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_current_tool_invocation", default=None
)


# Only ETXTBSY: executing a file another process still holds open for writing is transient by
# construction, since the writer closes it. Wider errnos (EBUSY, EAGAIN) also cover failures that
# repeat forever, and treating one of those as transient replaces a fast "previously failed setup"
# with a full rebuild on every call.
_TRANSIENT_ERRNOS = frozenset({errno.ETXTBSY})


def _is_transient_os_error(exc: BaseException) -> bool:
    """Whether ``exc``, or anything it was raised from, is an OS error worth retrying rather than caching.

    Args:
        exc (BaseException): The exception a build raised.

    Returns:
        bool: True when the failure says the machine was busy, not that this toolkit cannot build.
    """
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError) and current.errno in _TRANSIENT_ERRNOS:
            return True
        # ``raise ... from None`` sets __suppress_context__ to say the context is not the cause, so a
        # transient error that something deliberately disowned must not make its replacement transient.
        if current.__cause__ is not None:
            current = current.__cause__
        else:
            current = None if current.__suppress_context__ else current.__context__
    return False


_TORCH_CUDA_LINE = re.compile(r"^cuda\b[^=]*=\s*['\"](\d+)\.(\d+)", re.MULTILINE)
_JAX_CUDA_PLUGIN = re.compile(r"jax_cuda(\d+)_plugin-")


def _installed_cuda_builds(env_path: Path) -> dict[str, str | None]:
    """Return the torch and JAX CUDA builds installed in an env, such as ``cu126`` and ``cuda13``.

    Reads what the env holds rather than what the host recommended, since a toolkit can pin its own
    build. A package absent or built without CUDA gives None.

    Args:
        env_path (Path): The env's prefix.

    Returns:
        dict[str, str | None]: The ``Torch CUDA build`` and ``JAX CUDA build`` STATUS.txt fields.
    """
    torch_build = jax_build = None
    for site in env_path.glob("lib/python*/site-packages"):
        version_py = site / "torch" / "version.py"
        if torch_build is None and version_py.is_file():
            match = _TORCH_CUDA_LINE.search(version_py.read_text(errors="replace"))
            torch_build = f"cu{match[1]}{match[2]}" if match else None
        if jax_build is None:
            jax_build = next(
                (
                    f"cuda{m[1]}"
                    for d in site.glob("jax_cuda*_plugin-*.dist-info")
                    if (m := _JAX_CUDA_PLUGIN.match(d.name))
                ),
                None,
            )
    return {"Torch CUDA build": torch_build, "JAX CUDA build": jax_build}


def _build_status_lines(env: dict[str, str], env_path: Path) -> str:
    """Return the STATUS.txt lines recording the compute build an env was set up for.

    A CUDA build also records the driver it was built on and the torch and JAX CUDA builds it
    installed, which :meth:`ToolInstance._driver_too_old_reason` reads.

    Args:
        env (dict[str, str]): The setup environment, holding ``detect_compute_environment``'s values.
        env_path (Path): The env's prefix, read for its installed CUDA builds.

    Returns:
        str: The lines, each ending in a newline.
    """
    platform = env.get("DETECTED_COMPUTE_PLATFORM", "cpu")
    fields: dict[str, str | None] = {"Compute platform": platform}
    if platform == "cuda":
        fields["Driver"] = env.get("DETECTED_DRIVER_VERSION")
        fields.update(_installed_cuda_builds(env_path))
    return "".join(f"{name}: {value}\n" for name, value in fields.items() if value)


def _status_field(status: str, name: str) -> str | None:
    """Return the value of the first ``name: value`` line in a STATUS.txt.

    Matches whole line prefixes, so ``Setup hash`` never matches ``Last failed setup hash``.

    Args:
        status (str): The STATUS.txt contents.
        name (str): The field name, without the colon.

    Returns:
        str | None: The stripped value, or None when the field is absent.
    """
    prefix = f"{name}:"
    return next((line[len(prefix) :].strip() for line in status.splitlines() if line.startswith(prefix)), None)


def _device_change_needed(current: str, requested: str) -> bool:
    """Whether a worker on ``current`` must move to satisfy ``requested`` (auto/equivalent device forms = no move).

    ``requested`` is already resolved (see ``ToolInstance._resolve_device``), so it never takes the ``gpu`` form.
    """
    if not requested:
        return False
    try:
        cur, req = parse_device_string(current), parse_device_string(requested)
    except ValueError:
        return current != requested  # unparseable form: compare verbatim
    if req.devices is None:  # auto request (cuda / cudaxN) satisfied by any same-kind, same-count allocation
        return not (cur.kind == req.kind and cur.count == req.count)
    return (cur.kind, cur.devices) != (req.kind, req.devices)


_UNSET = "<unset>"

# Per toolkit, the reload fields a tool may leave undeclared without replacing a live worker. Add one
# only after checking that omitting it cannot change the model that tool gets, since whether the worker
# already holds the right model is a property of the worker's cache, which this layer cannot see. A field
# every tool declares needs no entry: those values are always compared.
_SHARED_RELOAD_FIELDS: dict[str, frozenset[str]] = {
    # The worker keys its model on ``(model_checkpoint, lm_dropout)`` and every tool sends both, so it
    # holds the requested model or rebuilds it.
    "esmfold2": frozenset({"lm_dropout"}),
}


def _reload_changes(
    spawned_with: dict[str, Any],
    reload_params: dict[str, Any],
    input_dict: dict[str, Any],
    *,
    shared_fields: frozenset[str],
) -> dict[str, tuple[Any, Any]]:
    """Return the reload values that keep a live worker from serving this call, as ``{key: (old, new)}``.

    ``spawned_with`` holds the reload values of the call that spawned the worker.

    The call must declare the values the worker was spawned with. A recorded field the call does not declare
    restarts the worker unless that field is opted in for this toolkit (``shared_fields``, see
    ``_SHARED_RELOAD_FIELDS``), which states that a tool not declaring it is unaffected by its value.

    So a reuse is allowed only when the worker is known to hold an equivalent model:

    - every field this call declares was recorded at spawn with the same value (one never recorded is unknown,
      so it restarts, with ``old`` reported as ``"<unset>"``), and
    - every recorded field this call sends without declaring it also matches, so a tool that pins a value
      (e.g. a fixed ``model_checkpoint``) never reuses a worker spawned with another.

    Recorded fields this call neither declares nor sends are ignored: they configure a model this tool does
    not use differently.

    Args:
        spawned_with (dict[str, Any]): Reload values recorded when the live worker was spawned.
        reload_params (dict[str, Any]): This call's declared reload fields and their values.
        input_dict (dict[str, Any]): This call's worker payload.
        shared_fields (frozenset[str]): Reload fields a call of this toolkit may leave undeclared without
            replacing the worker.

    Returns:
        dict[str, tuple[Any, Any]]: Each blocking field with its recorded and requested value; empty to reuse.
    """
    changes = {
        key: (spawned_with.get(key, _UNSET), value)
        for key, value in reload_params.items()
        if key not in spawned_with or spawned_with[key] != value
    }
    for key, recorded in spawned_with.items():
        if key in reload_params:
            continue
        if key not in shared_fields:
            # Nothing here can show the loaded model still suits a call that never declared this field, so
            # the worker is replaced rather than reused.
            changes[key] = (recorded, _UNSET)
        elif key in input_dict and input_dict[key] != recorded:
            changes[key] = (recorded, input_dict[key])
    return changes


def _dispatch_pins_worker() -> bool:
    """Whether the current tool call's worker must see only its leased GPU(s).

    True when the tool declares ``pin_visible_devices``, or when it is a GPU tool on a host whose
    GPUs are in Exclusive_Process mode (``DeviceManager.pins_gpu_workers``). Read from the
    ``@tool`` wrapper's invocation, so direct ``ToolInstance.run`` calls with no invocation keep
    the instance's setting.
    """
    invocation = _current_tool_invocation.get() or {}
    if invocation.get("pin_visible_devices"):
        return True
    return bool(invocation.get("uses_gpu")) and DeviceManager.get_instance().pins_gpu_workers


def _local_visible_device(device: str) -> str:
    """Local device a CVD-pinned worker sees: its N assigned GPUs become cuda:0..N-1; other kinds unchanged.

    Only cuda is pinned by renumbering. An mps worker is never pinned, so it keeps its device.
    """
    if not device or device == "cpu":
        return "cpu"
    try:
        spec = parse_device_string(device)
    except ValueError:
        return "cuda:0"
    if spec.kind != "cuda":
        return device
    return ",".join(f"cuda:{i}" for i in range(spec.count))


# Overlay of toolkit -> ToolInstance used by _auto_persist_scope. Checked by
# dispatch() Path 2 BEFORE the shared cache. ContextVar-backed so two
# concurrent callers each with a separate instance don't cross-contaminate.
_auto_persist_overlay: contextvars.ContextVar[dict[str, "ToolInstance"] | None] = contextvars.ContextVar(
    "_auto_persist_overlay", default=None
)


def _active_cache() -> dict[str, "ToolInstance"]:
    """Return the scope-local cache if inside scope(), else the global cache."""
    override = _scope_override.get()
    return override if override is not None else _instances


def _lookup_instance(key: str) -> "ToolInstance | None":
    """Return the cached instance for *key*, checking the auto-persist overlay first.

    Read-only — use :func:`_active_cache` for mutations. Overlays are
    ContextVar-backed so they take precedence and stay per-task/thread,
    preventing concurrent callers with distinct instances from colliding.
    """
    overlay = _auto_persist_overlay.get()
    if overlay is not None and key in overlay:
        return overlay[key]
    with _lock:
        return _active_cache().get(key)


def _resolve_instance_or_raise(
    instance: "str | ToolInstance | None",
    toolkit: str,
) -> "ToolInstance | None":
    """Normalize the ``instance`` kwarg shared by ``dispatch`` and the @tool wrapper.

    Semantics:
      * ``None`` -> returns ``None`` (caller's default-dispatch path).
      * ``ToolInstance`` -> returns it unchanged (caller owns the handle).
      * ``str`` -> looked up via :func:`_lookup_instance`. If found, returns it.
        If not found AND ``_persist_mode`` is active, returns ``None`` so
        dispatch can create-and-register under the string key. If not found
        AND ``_persist_mode`` is inactive, raises :class:`ValueError` — a
        string is a reference, not a creation request.

    Args:
        instance (str | ToolInstance | None): The caller-supplied ``instance``
            value. Strings are treated as cache keys that must already exist
            outside of a ``persist()`` / ``persist_tool()`` context.
        toolkit (str): Toolkit name, used in the error message to suggest
            a remediation (``ToolInstance.get`` / ``persist_tool``).

    Returns:
        ToolInstance | None: The resolved instance, or ``None`` when the
            caller passed ``None`` or an unresolved string inside persist mode.

    Raises:
        ValueError: When ``instance`` is a string not present in
            ``_instances`` and ``_persist_mode`` is inactive.
    """
    if instance is None or isinstance(instance, ToolInstance):
        return instance
    cached = _lookup_instance(instance)
    if cached is not None:
        return cached
    if _persist_mode.get():
        # Explicit opt-in: persist() / persist_tool() authorize auto-creation
        # under the supplied key. Let dispatch handle the actual `.get()`.
        return None
    raise ValueError(
        f"No cached ToolInstance for instance_name={instance!r}. "
        f"Create one with ToolInstance.get({toolkit!r}, instance_name={instance!r}) "
        f"or wrap the call in ToolInstance.persist_tool({toolkit!r}, "
        f"instance_name={instance!r}) before dispatching."
    )


def _run_setup_script(
    setup_script: Path,
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    toolkit: str,
) -> tuple[int, str]:
    """Run ``setup.sh``, capturing stdout+stderr to ``log_path``.

    Honors two environment variables on the caller side:

    - ``PROTO_ENV_VERBOSE=1`` mirrors each line of the subprocess output to
      this process's stderr as it arrives, so users see install progress
      live instead of waiting for the subprocess to finish.
    - ``PROTO_ENV_LOG_DIR=<path>`` copies the completed log to
      ``<PROTO_ENV_LOG_DIR>/<toolkit>_setup.log`` after the subprocess
      exits. Useful for inspecting setup output when the env directory
      itself is ephemeral — e.g. pointing ``PROTO_ENV_LOG_DIR`` at a
      persistent scratch path so a failed build's log is retrievable
      even after the env is rolled back.

    Args:
        setup_script (Path): Absolute path to ``setup.sh``.
        cwd (Path): Working directory for the subprocess.
        env (dict[str, str]): Environment variables for the subprocess.
        log_path (Path): Where to write the setup log. The parent
            directory must already exist.
        toolkit (str): Used to name the mirrored log file when
            ``PROTO_ENV_LOG_DIR`` is set.

    Returns:
        tuple[int, str]: Process return code and the full combined
            stdout+stderr as a string.
    """
    verbose = os.environ.get("PROTO_ENV_VERBOSE") == "1"
    mirror_dir = os.environ.get("PROTO_ENV_LOG_DIR")

    # A separate process group, so an interrupted caller can stop setup.sh and every installer it started
    proc = subprocess.Popen(
        ["bash", str(setup_script)],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None  # stdout=PIPE guarantees this

    try:
        with open(log_path, "wb") as log_file:
            for line in iter(proc.stdout.readline, b""):
                log_file.write(line)
                log_file.flush()
                if verbose:
                    sys.stderr.buffer.write(line)
                    sys.stderr.buffer.flush()
        proc.wait()
    finally:
        # Left running, it would keep installing into a folder the caller is about to delete or restore
        if proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()

    if mirror_dir:
        mirror_path = Path(mirror_dir)
        with suppress(OSError):
            mirror_path.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_path, mirror_path / f"{toolkit}_setup.log")

    combined_output = log_path.read_text(errors="replace") if log_path.exists() else ""
    return proc.returncode, combined_output


class ToolInstance:
    """Manage an isolated venv for a tool and (optionally) a persistent worker.

    Callers should use :meth:`dispatch` (one-shot, default) or opt into
    persistence via :meth:`persist_tool` (scoped) or :meth:`get` (manual).
    """

    _tool_dir_cache: ClassVar[dict[str, Path] | None] = None
    _build_failures: ClassVar[dict[str, str]] = {}
    _env_build_locks: ClassVar[dict[str, threading.Lock]] = {}
    # Qualified names already warned about running on a platform their env is not verified on.
    _platform_warned: ClassVar[set[str]] = set()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------
    @classmethod
    def get(
        cls,
        toolkit: str,
        *,
        backend: str = REFERENCE,
        instance_name: str | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> "ToolInstance":
        """Return (or create) a ToolInstance for *toolkit* on *backend*.

        Passing ``instance_name="K"`` registers the instance in the shared
        cache under ``"K"`` so later ``dispatch(..., instance="K")`` calls
        can reference it. Strings are references: outside of a :meth:`persist`
        / :meth:`persist_tool` context, an unknown name raises ``ValueError``.

        Args:
            toolkit (str): Worker-group folder name (e.g. ``"esm2"``, ``"progen2"``).
                Accepts either a toolkit or a registered tool_key; tool_keys are
                normalized to their toolkit.
            backend (str): Backend whose worker the instance runs (see ``__init__``).
            instance_name (str | None): Explicit cache key. When None, the instance
                is cached under its qualified name (see ``_qualified_name``) so that
                different operations on the same model share one worker.
            env_overrides (dict[str, str] | None): Per-instance env vars passed
                to the worker subprocess on spawn. Only applied when this call
                actually creates the instance — if the cache already holds an
                instance for ``key``, its existing overrides are kept. Used by
                ToolPool's CPU fan-out to pin per-worker thread budgets.
        """
        toolkit = cls._normalize_toolkit(toolkit)
        backend = cls._resolve_backend_name(toolkit, backend)
        key = instance_name if instance_name is not None else cls._qualified_name(toolkit, backend)
        with _lock:
            cache = _active_cache()
            if key in cache:
                logger.debug("Returning cached ToolInstance for key=%r", key)
                if instance_name is not None:  # the default key is the qualified name, so only a name can mismatch
                    cls._check_instance_matches(cache[key], toolkit, backend)
                return cache[key]
        # Create outside lock - __init__ is lightweight now (no venv build)
        new_inst = cls(toolkit, backend=backend, env_overrides=env_overrides)
        with _lock:
            cache = _active_cache()
            # Double-check - another thread may have created it
            if key in cache:
                logger.debug("Returning cached ToolInstance for key=%r", key)
                if instance_name is not None:  # the default key is the qualified name, so only a name can mismatch
                    cls._check_instance_matches(cache[key], toolkit, backend)
                return cache[key]
            logger.debug("Creating new ToolInstance for %r (key=%r)", toolkit, key)
            cache[key] = new_inst
            if not hasattr(new_inst, "_cache_keys"):
                new_inst._cache_keys = set()
            new_inst._cache_keys.add(key)
            return new_inst

    @classmethod
    def clear_all(cls) -> None:
        """Stop all workers and clear the instance cache."""
        with _lock:
            cache = _active_cache()
            logger.debug("Clearing all cached ToolInstances (%d)", len(cache))
            snapshot = list(cache.values())
            cache.clear()
        for inst in snapshot:
            inst.shutdown()

    @classmethod
    def shutdown_instance(cls, instance_name: str) -> None:
        """Shut down and remove a single cached instance by its cache key.

        This is the escape-hatch for when you don't have the object handy.
        Prefer calling :meth:`shutdown` on the instance directly when
        possible.  No-op if *instance_name* is not in the cache.

        Args:
            instance_name (str): Cache key of the instance to shut down.
        """
        with _lock:
            inst = _active_cache().pop(instance_name, None)
        if inst is not None:
            logger.debug("Closing ToolInstance for key=%r", instance_name)
            inst.shutdown()

    @classmethod
    def dispatch(
        cls,
        toolkit: str,
        input_dict: dict[str, Any],
        *,
        instance: "str | ToolInstance | None" = None,
        script_path: Path | str | None = None,
        config: BaseConfig | None = None,
    ) -> dict[str, Any]:
        """Run a tool, reusing a cached persistent instance if one exists.

        Tool wrappers use this entry point to find an existing worker or start
        a one-shot subprocess. Workers cached through :meth:`persist`,
        :meth:`persist_tool`, or :meth:`get` are reused.

        Args:
            toolkit (str): Worker-group folder name (e.g. ``"esm2"``).
                Accepts either a toolkit or a registered tool_key; tool_keys
                are normalized to their toolkit.
            input_dict (dict[str, Any]): JSON-serializable input for the standalone script.
            instance (str | ToolInstance | None): How to route the call.
                A ``ToolInstance`` is used directly. A string is a **reference**
                to an already-registered cache entry — it must exist in
                ``_instances`` (via :meth:`get` or :meth:`persist_tool`), else
                ``ValueError`` is raised. Inside a :meth:`persist` /
                :meth:`persist_tool` context strings may auto-create under the
                named key. ``None`` falls back to the toolkit-keyed default
                (cached instance, persist-mode auto-create, or one-shot).
            script_path (Path | str | None): Override the default standalone script.
            config (BaseConfig | None): Tool configuration object. When provided,
                verbose, timeout, reload_on, and the backend are derived from it.

        Raises:
            ValueError: If ``instance`` is a string not present in
                ``_instances`` and no persist context is active.
        """
        toolkit = cls._normalize_toolkit(toolkit)
        # The @tool wrapper stamps the resolved backend on the config before the tool runs
        backend = (config.backend if config is not None else None) or REFERENCE
        # Read effective_timeout() so tools can derive the cap from other fields.
        if config is not None:
            verbose = config.verbose
            timeout = config.effective_timeout()
            reload_on = type(config).reload_fields(backend)
        else:
            verbose = 0
            timeout = DEFAULT_TIMEOUT
            reload_on = None
        # Path 1: caller passed a ToolInstance object directly - use as-is.
        if isinstance(instance, ToolInstance):
            logger.debug("dispatch(%s): using provided ToolInstance", toolkit)
            cls._check_instance_matches(instance, toolkit, backend)
            return instance.run(
                input_dict,
                script_path=script_path,
                verbose=verbose,
                timeout=timeout,
                reload_on=reload_on,
            )
        # Path 2: string reference - must resolve, or be inside persist mode.
        # Raises ValueError otherwise (strings are references, not creation requests).
        if isinstance(instance, str):
            resolved = _resolve_instance_or_raise(instance, toolkit)
            if resolved is not None:
                logger.debug("dispatch(%s): reusing cached instance (key=%r)", toolkit, instance)
                cls._check_instance_matches(resolved, toolkit, backend)
                return resolved.run(
                    input_dict,
                    script_path=script_path,
                    verbose=verbose,
                    timeout=timeout,
                    reload_on=reload_on,
                )
            # Inside persist mode with an unresolved string: create + register under it.
            logger.debug("dispatch(%s): persist mode, auto-caching instance (key=%r)", toolkit, instance)
            return cls.get(toolkit, backend=backend, instance_name=instance).run(
                input_dict,
                script_path=script_path,
                verbose=verbose,
                timeout=timeout,
                reload_on=reload_on,
            )
        # Path 3: instance is None - the default key for this toolkit and backend.
        key = cls._qualified_name(toolkit, backend)
        cached = _lookup_instance(key)
        if cached is not None:
            logger.debug("dispatch(%s): reusing cached instance (key=%r)", toolkit, key)
            return cached.run(
                input_dict,
                script_path=script_path,
                verbose=verbose,
                timeout=timeout,
                reload_on=reload_on,
            )
        if _persist_mode.get():
            logger.debug("dispatch(%s): persist mode, auto-caching instance (key=%r)", toolkit, key)
            return cls.get(toolkit, backend=backend).run(
                input_dict,
                script_path=script_path,
                verbose=verbose,
                timeout=timeout,
                reload_on=reload_on,
            )
        # Path 4: no cached instance - ephemeral one-shot subprocess.
        logger.debug("dispatch(%s): no cached instance, running one-shot", toolkit)
        return cls._oneshot(
            toolkit,
            input_dict,
            backend=backend,
            script_path=script_path,
            verbose=verbose,
            timeout=timeout,
        )

    @classmethod
    def _oneshot(
        cls,
        toolkit: str,
        input_dict: dict[str, Any],
        *,
        backend: str = REFERENCE,
        script_path: Path | str | None = None,
        verbose: int = 0,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Run a tool once and release its subprocess afterward.

        For GPU calls, hold a transient DeviceManager lease so concurrent
        one-shot calls do not use the same GPU.

        Args:
            toolkit (str): Model-level folder name (e.g. ``"esm2"``).
            input_dict (dict[str, Any]): JSON-serializable input for the standalone script.
            backend (str): Backend whose worker runs the call.
            script_path (Path | str | None): Override the default standalone script.
            verbose (int): Verbosity level on the 0/1/2/3 scale; see :class:`BaseConfig`.
            timeout (int | None): Maximum execution time in seconds.
        """
        inst = cls(toolkit, backend=backend)
        effective_script = Path(script_path) if script_path else inst.script_path
        device = input_dict.get("device")
        if device:
            device = inst._resolve_device(device)
            input_dict = {**input_dict, "device": device}
        pinned = _dispatch_pins_worker()

        if device and is_accelerator(device):
            dm = DeviceManager.get_instance()
            lease_timeout = float((timeout or DEFAULT_TIMEOUT) + 60)
            with dm.lease(toolkit, device=device, timeout=lease_timeout) as allocated:
                leased_input = {**input_dict, "device": allocated}
                return inst._run_oneshot(
                    leased_input,
                    script_path=effective_script,
                    verbose=verbose,
                    timeout=timeout,
                    pin_visible_devices=pinned,
                )
        else:
            return inst._run_oneshot(
                input_dict,
                script_path=effective_script,
                verbose=verbose,
                timeout=timeout,
                pin_visible_devices=pinned,
            )

    @classmethod
    @contextmanager
    def persist_tool(
        cls,
        toolkit: str,
        *,
        backend: str = REFERENCE,
        instance_name: str | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> Generator["ToolInstance", None, None]:
        """Context manager that caches a persistent worker for its duration.

        Tool wrappers called inside the block will find the cached
        instance via :meth:`dispatch` and reuse it::

            with ToolInstance.persist_tool("esmfold"):
                for i in range(500):
                    output = run_esmfold(inputs, config)

        The worker is shut down and removed from the cache on exit.

        Args:
            toolkit (str): Worker-group folder name (e.g. ``"esmfold"``).
                Accepts either a toolkit or a registered tool_key; tool_keys are
                normalized to their toolkit.
            backend (str): Backend whose worker the instance runs (see ``__init__``).
            instance_name (str | None): Explicit cache key. When None, uses the qualified name.
            env_overrides (dict[str, str] | None): Per-instance env vars passed
                to the worker subprocess on spawn. Only applied when this call
                creates the instance.
        """
        toolkit = cls._normalize_toolkit(toolkit)
        backend = cls._resolve_backend_name(toolkit, backend)
        if instance_name is not None:
            # Named: always cache under the given name
            inst = cls.get(toolkit, backend=backend, instance_name=instance_name, env_overrides=env_overrides)
            try:
                yield inst
            finally:
                cls.shutdown_instance(instance_name)
        else:
            # Anonymous: atomically check-and-claim the default slot
            key = cls._qualified_name(toolkit, backend)
            with _lock:
                cache = _active_cache()
                if key not in cache:
                    inst = cls(toolkit, backend=backend, env_overrides=env_overrides)
                    cache[key] = inst
                    if not hasattr(inst, "_cache_keys"):
                        inst._cache_keys = set()
                    inst._cache_keys.add(key)
                    owns_slot = True
                else:
                    owns_slot = False
            if owns_slot:
                try:
                    yield inst
                finally:
                    cls.shutdown_instance(key)
            else:
                # Slot taken: don't cache (user must pass instance=)
                logger.warning(
                    "A persistent instance for %r with the default "
                    "instance_name is already cached. This new instance "
                    "will NOT be automatically used by tool calls and "
                    "must be explicitly specified — pass instance=<this "
                    "instance> to run_*() calls, or use instance_name= "
                    "to give it a unique cache key. It runs a separate worker, "
                    "so unless GPU sharing is enabled it evicts the cached "
                    "instance's worker from a GPU they both want.",
                    key,
                )
                inst = cls(toolkit, backend=backend, env_overrides=env_overrides)
                try:
                    yield inst
                finally:
                    inst.shutdown()

    @classmethod
    @contextmanager
    def scope(cls) -> Generator[None, None, None]:
        """Context manager that provides an isolated ToolInstance cache.

        Uses a ``contextvars.ContextVar`` so only the current
        thread/async-task sees the scoped cache.  Other threads
        continue using the global ``_instances`` unaffected::

            with ToolInstance.scope():
                tool = ToolInstance.get("esm2")
                result = tool.run(...)
            # worker killed, previous cache restored
        """
        scoped_cache: dict[str, ToolInstance] = {}
        token = _scope_override.set(scoped_cache)
        try:
            yield
        finally:
            _scope_override.reset(token)
            for inst in scoped_cache.values():
                inst.shutdown()

    @classmethod
    @contextmanager
    def persist(cls) -> Generator[None, None, None]:
        """Context manager that auto-caches tools on first dispatch.

        Any tool called inside the block via :meth:`dispatch` is
        automatically cached on first use — subsequent calls to the
        same tool reuse the warm worker.  On exit, all auto-created
        instances are shut down and GPU memory is freed.

        Uses an isolated :meth:`scope` internally, so auto-created
        instances never pollute the global cache::

            with ToolInstance.persist():
                run_esmfold(inputs, config)  # auto-cached
                run_esm2_score(inputs2, config2)  # also auto-cached
                run_esmfold(inputs3, config)  # reuses cached
            # everything cleaned up on exit

        Nestable — each ``persist()`` block gets a separate scope.
        Thread-safe — persist mode is per-thread (uses contextvars).
        """
        token = _persist_mode.set(True)
        try:
            with cls.scope():
                yield
        finally:
            _persist_mode.reset(token)

    @classmethod
    def _check_instance_matches(cls, instance: "ToolInstance", toolkit: str, backend: str) -> None:
        """Raise unless ``instance`` runs ``toolkit``'s worker for ``backend``.

        Raises:
            ValueError: If ``instance`` runs another toolkit, or another backend's worker.
        """
        if instance.toolkit != toolkit:
            raise ValueError(
                f"ToolInstance toolkit mismatch: instance.toolkit={instance.toolkit!r} != outer toolkit={toolkit!r}"
            )
        if instance.backend != cls._env_backend(toolkit, backend):
            raise ValueError(
                f"ToolInstance backend mismatch: instance.backend={instance.backend!r} runs a different worker "
                f"than backend={backend!r}; create the instance with backend={backend!r}"
            )

    @classmethod
    @contextmanager
    def _auto_persist_scope(
        cls,
        toolkit: str,
        *,
        backend: str = REFERENCE,
        instance: "ToolInstance | None" = None,
    ) -> Generator[None, None, None]:
        """Internal: seed a thread-local overlay so preprocess + dispatch share one worker.

        Called by the ``@tool`` wrapper when a tool has a custom ``preprocess``
        or an explicit ``instance=`` is passed. Inner same-toolkit dispatches
        find the seeded instance via ``dispatch`` Path 2 and reuse it.

        No-op (nesting-safe) if the instance for *toolkit* on *backend* is
        already visible via the overlay or the shared cache. A caller-provided
        *instance* is seeded but not shut down on exit (caller owns it); a fresh
        instance is created and shut down on exit.

        Raises:
            ValueError: If ``instance`` runs another toolkit, or another backend's worker.
        """
        toolkit = cls._normalize_toolkit(toolkit)
        if instance is not None:
            cls._check_instance_matches(instance, toolkit, backend)
        key = cls._qualified_name(toolkit, backend)
        if _lookup_instance(key) is not None:
            yield
            return

        scoped_inst = instance if instance is not None else cls(toolkit, backend=backend)
        overlay = _auto_persist_overlay.get() or {}
        token = _auto_persist_overlay.set({**overlay, key: scoped_inst})
        try:
            yield
        finally:
            _auto_persist_overlay.reset(token)
            if instance is None:
                if _persist_mode.get():
                    with _lock:
                        cache = _active_cache()
                        if not hasattr(scoped_inst, "_cache_keys"):
                            scoped_inst._cache_keys = set()
                        if cache.setdefault(key, scoped_inst) is scoped_inst:
                            scoped_inst._cache_keys.add(key)
                        else:
                            # Slot already claimed (e.g. a concurrent call) — drop ours.
                            scoped_inst.shutdown()
                else:
                    scoped_inst.shutdown()

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------
    def __init__(self, toolkit: str, *, backend: str = REFERENCE, env_overrides: dict[str, str] | None = None) -> None:
        """Initialize ToolInstance.

        Args:
            toolkit (str): Either a toolkit (folder name like ``"pyrosetta"``)
                or a registered tool_key (``"pyrosetta-energy"``). Tool keys are
                auto-normalized to their toolkit via the registry.
            backend (str): Backend whose worker this instance runs. A backend
                without its own ``standalone_<backend>/`` folder runs the
                reference worker, so the instance is the reference instance.
            env_overrides (dict[str, str] | None): Per-instance env vars
                forwarded to the worker subprocess on spawn (final layer,
                wins over every other source). Used by ToolPool's CPU
                fan-out to pin ``OMP_NUM_THREADS`` etc. per worker.
        """
        # Accept either a toolkit or a tool_key for ergonomic flexibility.
        toolkit = self._normalize_toolkit(toolkit)
        self.toolkit = self._validate_toolkit(toolkit)
        # The backend whose folder this instance runs, and the name it is cached and recorded under.
        self.backend = self._env_backend(toolkit, self._resolve_backend_name(toolkit, backend))
        self.qualified_name = self._qualified_name(toolkit, self.backend)
        self.device = "cpu"

        env_root = self._get_tool_envs_root()
        env_root.mkdir(parents=True, exist_ok=True)

        env_def_dir, env_name = self._resolve_env_def(toolkit, self.backend)
        self.env_name = env_name
        self.env_path = env_root / f"{env_name}_env"
        if len(str(self.env_path)) > MAX_ENV_PREFIX_LEN:
            raise RuntimeError(
                f"Tool environment path is too long for conda's binary-relocation limit: "
                f"{self.env_path} exceeds {MAX_ENV_PREFIX_LEN} chars and would corrupt env "
                f"binaries. Set PROTO_HOME to a shorter path."
            )
        self.setup_script = env_def_dir / "setup.sh"
        self.script_path = self._find_script(toolkit, self.backend)
        self._tool_env_vars = _parse_env_vars_file(env_def_dir / "env_vars.txt")
        self._env_overrides = env_overrides

        self._env_ready = False
        self._cache_keys: set[str] = set()
        # Name of this instance's DeviceManager allocation; fixed at its first device request.
        self._dm_name: str | None = None
        self._instance_lock = threading.RLock()  # protects _worker lifecycle
        self._worker: PersistentWorker | None = None
        # Tracks previous reload-field values for restart detection
        self._reload_params: dict[str, Any] = {}
        # Latches True if any dispatch sets gpu_only; eviction then uses the
        # worker-kill path. See notes/tool-environments.md.
        self._gpu_only: bool = False
        # Latches True if any dispatch pins the worker (CVD-pinned worker, respawns on device change).
        self._pin_visible_devices: bool = False
        # The visibility the live worker was spawned with, compared on each dispatch.
        self._worker_pinned: bool = False

    def _ensure_env(self) -> None:
        """Build the tool's environment if it doesn't exist or is broken.

        Called lazily on first actual execution (not during ``__init__``),
        so that the double-check-locking loser in ``get()`` discards only
        a lightweight object — not one that already built an environment.

        Fails fast if this tool already failed to build in this process.
        On a cross-session failure (FAILED STATUS.txt from a previous run),
        logs a warning and retries the build.

        Raises:
            UnverifiedPlatformWarning: Under ``PROTO_STRICT_PLATFORMS=1``, when the env is not
                verified on this platform.
        """
        self._purge_legacy_helper_copies()
        if getattr(self, "_env_ready", False):
            return
        self._check_platform()
        if self.qualified_name in self._build_failures:
            tail = self._build_failures[self.qualified_name]
            sentinel = self._parse_asset_sentinel(tail)
            if sentinel is not None:
                toolkit, asset_kind = sentinel
                raise MissingAssetError(toolkit, asset_kind, tail)
            raise RuntimeError(
                f"{self.toolkit}: previously failed setup; last error: {tail or '<no stderr>'}{self._fix_env_hint()}"
            )
        # Show one-time notice if using default storage locations
        from proto_tools.utils.proto_home import show_first_run_notice

        show_first_run_notice()

        # Serialize builds for a physical environment across threads and processes.
        with _lock:
            if self.env_name not in self._env_build_locks:
                self._env_build_locks[self.env_name] = threading.Lock()
        with self._env_build_locks[self.env_name], self._env_build_process_lock():
            # Another thread may have recorded a failure before this one acquired the lock.
            if self.qualified_name in self._build_failures:
                tail = self._build_failures[self.qualified_name]
                sentinel = self._parse_asset_sentinel(tail)
                if sentinel is not None:
                    toolkit, asset_kind = sentinel
                    raise MissingAssetError(toolkit, asset_kind, tail)
                raise RuntimeError(f"{self.toolkit}: previously failed setup; last error: {tail or '<no stderr>'}")

            if not self.env_path.exists() or not self._is_env_ok():
                if not self.env_path.exists():
                    logger.info(
                        "First-time setup for %s. Installing dependencies. "
                        "This is a one-time process; subsequent runs will start much faster.",
                        self.toolkit,
                    )
                # Check for a stale status from a previous session
                status_file = self.env_path / "STATUS.txt"
                if status_file.exists():
                    status = status_file.read_text()
                    if status.startswith("SUCCESS"):
                        current_hash = self._setup_hash()
                        # With unchanged setup files, the env is being set up again for its weights
                        unchanged = _status_field(status, "Setup hash") == current_hash
                        problem = weights_problem(self.env_path) if unchanged else None
                        # A rebuild that failed with these setup files was recorded when the working env was restored
                        if _status_field(status, "Last failed setup hash") == current_hash:
                            logger.warning(
                                "'%s' previously failed to rebuild with the same setup files (hash=%s): %s. "
                                "Retrying; the failed build's log is at %s",
                                self.toolkit,
                                current_hash,
                                _status_field(status, "Last failed error"),
                                _status_field(status, "Last failed log"),
                            )
                        # A rebuild for the GPU or this driver is reported by _create_env, which every rebuild runs
                        elif unchanged and (
                            self._built_without_gpu_now_visible(status) or self._driver_too_old_reason(status)
                        ):
                            pass
                        elif problem is not None:
                            logger.info(
                                "Setting up %s again to download its weights: %s",
                                self.toolkit,
                                problem,
                            )
                        else:
                            logger.info(
                                "Setup files changed for %s, rebuilding environment",
                                self.toolkit,
                            )
                    elif status.startswith("FAILED"):
                        current_hash = self._setup_hash()
                        if _status_field(status, "Setup hash") == current_hash:
                            summary = self._failure_summary()
                            hint = f": {summary}" if summary else ""
                            logger.warning(
                                "'%s' previously failed to build with the "
                                "same setup files (hash=%s)%s. Retrying — "
                                "if this keeps failing, the tool may not be "
                                "compatible with your system, or you may "
                                "need to accept a license agreement (e.g. "
                                "Hugging Face). Check logs for details.",
                                self.toolkit,
                                current_hash,
                                hint,
                            )
                        else:
                            logger.info(
                                "Setup files changed for %s — retrying venv build",
                                self.toolkit,
                            )
                try:
                    self._create_env()
                except Exception as exc:
                    # Store exception message as fallback if _create_env didn't populate _build_failures
                    # Recording a failure makes every later call in this process fail without retrying, which
                    # is right for a build that will fail the same way again. A transient OS error says
                    # nothing about this toolkit, so it is raised without being remembered.
                    if self.qualified_name not in self._build_failures and not _is_transient_os_error(exc):
                        self._build_failures[self.qualified_name] = str(exc)
                    raise
            # Under the build lock, so a rebuild can't replace the env mid-read and processes starting together warm
            # it once: the rest find it cached.
            self._warm_shared_libraries()
        self._env_ready = True

    def _check_platform(self) -> None:
        """Note once per toolkit and backend that the env is not verified on this platform, or raise in strict mode.

        A platform its ``platforms.yaml`` marks incompatible warns; an untested one logs at INFO.

        Raises:
            UnverifiedPlatformWarning: Under ``PROTO_STRICT_PLATFORMS=1``, when the env is not
                verified on this platform.
        """
        strict = strict_platforms()
        if not strict and self.qualified_name in self._platform_warned:
            return
        platforms_dir = toolkit_platforms_dir(self.toolkit, self.backend)
        if (
            platforms_dir is None
            or (warning := unverified_platform_warning(self.qualified_name, platforms_dir)) is None
        ):
            return
        if strict:
            raise warning
        self._platform_warned.add(self.qualified_name)
        if incompatible_here(platforms_dir):
            warnings.warn(warning, stacklevel=3)
        else:
            logger.info("%s", warning)

    def _warm_shared_libraries(self) -> None:
        """Pre-read this env's large shared libraries, where that is worth doing.

        ``import torch`` mmaps gigabytes of CUDA libraries, and on a parallel filesystem each
        page fault is a network round-trip, so the first run on a node can spend far longer
        waiting on them than computing. Reading the files sequentially first fills the same
        page cache much faster.

        Skipped unless page faults on the env's largest library are measured to be slow, which
        a local disk, a fast network filesystem, and an already-cached library all avoid.
        Warm-up is optional, including the fingerprint lookup that reads setup
        files. If anything fails, skip warm-up so :meth:`_ensure_env` can still
        run. See :mod:`proto_tools.utils.env_warmup`.
        """
        try:
            warm_environment(self.env_path, self._setup_hash())
        except Exception as error:
            logger.debug("Skipping the %s env warm-up: %s", self.toolkit, error)

    @contextmanager
    def _env_build_process_lock(self) -> Generator[None, None, None]:
        """Hold the lock that serializes building this env across processes sharing ``PROTO_HOME``.

        The lock file sits beside the env rather than inside it, because a rebuild deletes the env
        directory. Logs when another process holds the lock, so a long wait does not look like a hang.

        Raises:
            filelock.Timeout: If the other process holds the lock past :data:`ENV_BUILD_LOCK_TIMEOUT`.
        """
        from filelock import FileLock, Timeout

        self.env_path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(self.env_path.parent / f".{self.env_path.name}.build.lock")
        try:
            lock.acquire(timeout=0)
        except Timeout:
            logger.info("Another process is building the %s environment; waiting for it to finish.", self.env_name)
            lock.acquire(timeout=ENV_BUILD_LOCK_TIMEOUT)
        try:
            yield
        finally:
            lock.release()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(
        self,
        input_dict: dict[str, Any],
        *,
        script_path: Path | str | None = None,
        verbose: int = 0,
        timeout: int | None = None,
        reload_on: set[str] | None = None,
    ) -> dict[str, Any]:
        """Execute *input_dict* in the tool's venv and return the result.

        Args:
            input_dict (dict[str, Any]): JSON-serializable input for the standalone script.
            script_path (Path | str | None): Override the default standalone script.
            verbose (int): Verbosity level on the 0/1/2/3 scale; see :class:`BaseConfig`.
            timeout (int | None): Maximum seconds to wait.
            reload_on (set[str] | None): Config field names whose value changes should
                trigger a persistent worker restart.
        """
        effective_script = Path(script_path) if script_path else self.script_path
        with self._instance_lock:
            return self._run_persistent(
                input_dict,
                script_path=effective_script,
                verbose=verbose,
                timeout=timeout,
                reload_on=reload_on,
            )

    def ensure_ready(self) -> None:
        """Ensure the tool's venv is built and ready.

        Call this when you need direct access to venv binaries or files
        without running the tool through :meth:`dispatch` or :meth:`run`.
        See ``tests/dummy_data/create_mini_mmseqs_db.py`` for an example
        (used to access the mmseqs binary directly for database setup).
        """
        self._ensure_env()

    def shutdown(self, remove_from_cache: bool = True) -> None:
        """Stop the persistent worker (if any) and optionally remove from cache.

        Args:
            remove_from_cache (bool): If True, removes the instance from the cache.
                If False, keeps it so it can be restarted on next use.
        """
        # Defensive: atexit may call shutdown() on a partially-initialized
        # instance if __init__ raised after the atexit handler was registered.
        instance_lock = getattr(self, "_instance_lock", None)
        if instance_lock is not None:
            with instance_lock:
                worker = getattr(self, "_worker", None)
                self._worker = None
        else:
            worker = getattr(self, "_worker", None)
        if worker is not None:
            name = getattr(self, "toolkit", "?")
            logger.debug("Shutting down persistent worker for %s", name)
            worker.stop()

        # Release device from DeviceManager
        dm_name = getattr(self, "_dm_name", None)
        if dm_name is not None:
            DeviceManager.get_instance().release_device(dm_name)

        # Optionally evict from cache by stored keys
        cache_keys: set[str] = getattr(self, "_cache_keys", set())
        if remove_from_cache:
            with _lock:
                cache = _active_cache()
                for k in cache_keys:
                    cache.pop(k, None)

    def _device_manager_name(self) -> str:
        """Return the name of this instance's DeviceManager allocation, fixing it on first use.

        An instance owns at most one worker process, so it gets a dedicated allocation record: its
        cache key when it has one, otherwise a unique ``<qualified name>#<n>``. Falling back to the
        qualified name would let an uncached instance (a nested ``persist_tool``, a direct
        ``ToolInstance(toolkit)``) share a cached instance's record. DeviceManager would then
        record one worker even though two workers use the GPU, so it would skip eviction.
        On an ``Exclusive_Process`` GPU, the second worker would fail to create a CUDA context. The name never changes once
        set, since the allocation is released under it at shutdown. Callers hold
        ``_instance_lock``.

        Returns:
            str: The allocation name.
        """
        if self._dm_name is None:
            self._dm_name = (
                next(iter(self._cache_keys))
                if self._cache_keys
                else f"{self.qualified_name}#{next(_uncached_allocation_ids)}"
            )
        return self._dm_name

    def _to(self, device: str) -> "ToolInstance":
        """Move this tool instance to a different device (internal).

        Called by device mismatch detection in ``_run_persistent`` (e.g.,
        recovery from CPU after eviction, or explicit device change).
        Not part of the public API — device changes should be driven by
        the config's ``device`` field at ``run()`` time.

        Sends a ``to_device`` command to the persistent worker subprocess,
        which moves the model to the specified device. Updates DeviceManager
        allocation tracking.

        Args:
            device (str): Target device (e.g., ``"cpu"``, ``"cuda"``, ``"cuda:0"``).

        Returns:
            ToolInstance: Self, for method chaining.
        """
        device = self._resolve_device(device)
        with self._instance_lock:
            instance_name = self._device_manager_name()

            # If no worker exists yet, just update internal device tracking
            if self._worker is None:
                self.device = device
                logger.debug(
                    "ToolInstance._to(%s): No worker yet, device will be used on first run",
                    device,
                )
                return self

            # Send to_device command to worker
            def _move_worker(target_device: str) -> None:
                """Callback to send to_device command to worker subprocess."""
                if self._worker is not None:
                    command = {"command": "to_device", "device": target_device}
                    try:
                        result = self._worker.send(command, timeout=DEVICE_MOVE_TIMEOUT)
                        if not result.get("success", False):
                            logger.warning("Worker to_device returned success=False: %s", result)
                    except Exception as e:
                        logger.error("Failed to move worker to %s: %s", target_device, e)
                        raise

            # Update DeviceManager allocation and invoke move
            device_manager = DeviceManager.get_instance()
            resolved = device_manager.move_to_device(
                instance_name=instance_name,
                target_device=device,
                worker_callback=_move_worker,
            )

            # Update internal tracking with resolved device (e.g., "cuda" → "cuda:0")
            if resolved is not None:
                self.device = resolved

            return self

    def get_memory_stats(self) -> dict[str, Any]:
        """Get memory statistics from the worker process.

        Queries the persistent worker subprocess for its current memory usage.
        Only works with PyTorch and JAX tools that have implemented the
        ``get_memory_stats()`` function in their standalone/inference.py.

        Returns per-instance memory usage as reported by the framework (torch.cuda
        or JAX), which tracks only the memory allocated by this specific model
        instance within the worker process.

        Returns:
            dict[str, Any]: Memory statistics with standardized keys (available,
                framework, allocated_bytes, max_allocated_bytes) plus framework-specific
                keys. Returns ``{"available": False}`` if no worker is running.

        Example:
            >>> tool = ToolInstance.get("esm2", instance_name="esm2_1")
            >>> with ToolInstance.persist_tool("esm2", instance_name="esm2_1"):
            ...     result = run_esm2_sample(inputs, config, instance="esm2_1")
            ...     stats = tool.get_memory_stats()
            ...     if stats["available"]:
            ...         print(f"ESM2 using {stats['allocated_bytes'] / 1e9:.2f} GB")
        """
        with self._instance_lock:
            # If no worker, can't get stats
            if self._worker is None:
                return {
                    "available": False,
                    "error": "No worker running - start persistent worker first",
                }

            # Send get_memory_stats command to worker
            command = {"command": "get_memory_stats"}
            try:
                return self._worker.send(command, timeout=10)
            except Exception as e:
                logger.error("Failed to get memory stats: %s", e)
                return {"available": False, "error": str(e)}

    # ------------------------------------------------------------------
    # Warmup timeout - per-config first-run detection
    # ------------------------------------------------------------------
    def _config_marker_path(self, reload_params: dict[str, Any]) -> Path:
        """Return the marker file path for a specific reload-param combination.

        Args:
            reload_params (dict[str, Any]): Current reload_on_change field values.

        Each unique set of reload_on_change values (e.g., model_name) gets a
        separate marker, so switching to a new checkpoint triggers the warmup timeout.
        """
        key = hashlib.sha256(json.dumps(reload_params, sort_keys=True, default=str).encode()).hexdigest()[:12]
        return self.env_path / f".warmup_complete_{key}"

    def _needs_warmup(self, reload_params: dict[str, Any]) -> bool:
        """Check if this config combination has never completed successfully.

        Args:
            reload_params (dict[str, Any]): Current reload_on_change field values.

        Returns True if this specific set of reload_on_change values has
        never been run before, indicating checkpoints may need to be
        downloaded.
        """
        return not self._config_marker_path(reload_params).exists()

    def _mark_warmup_complete(self, reload_params: dict[str, Any]) -> None:
        """Mark that a config combination completed successfully."""
        with suppress(OSError):
            self._config_marker_path(reload_params).touch()

    def _apply_warmup_timeout(
        self,
        timeout: int | None,
        reload_params: dict[str, Any] | None = None,
    ) -> int | None:
        """Apply warm-up timeout for first run of a config combination.

        On the first use of a reload_on_change config combination, tools
        may need to download large checkpoint files. Use an extended
        timeout (60 minutes or the configured timeout, whichever is
        larger) to allow time for downloads.

        ``timeout=None`` is preserved as-is (no warm-up extension).

        Args:
            timeout (int | None): The configured timeout in seconds, or None for no timeout.
            reload_params (dict[str, Any] | None): Current reload_on_change field values.

        Returns:
            int | None: The effective timeout to use (extended on first run).
        """
        # Honor explicit opt-out: no warm-up extension when the user asked for no cap.
        if timeout is None:
            return None
        WARMUP_TIMEOUT = 3600  # 60 minutes
        params = reload_params or {}
        if self._needs_warmup(params):
            effective_timeout = max(WARMUP_TIMEOUT, timeout)
            if params:
                config_desc = ", ".join(f"{k}={v!r}" for k, v in sorted(params.items()))
                logger.info(
                    "First run of %s with %s. Model weights may need to download; "
                    "subsequent runs with this configuration will be faster.",
                    self.toolkit,
                    config_desc,
                )
            logger.debug(
                "Using extended warm-up timeout: %ds (configured: %ds)",
                effective_timeout,
                timeout,
            )
            return effective_timeout
        return timeout

    # ------------------------------------------------------------------
    # Persistent execution
    # ------------------------------------------------------------------
    def _run_persistent(
        self,
        input_dict: dict[str, Any],
        *,
        script_path: Path | None = None,
        verbose: int = 0,
        timeout: int | None = None,
        reload_on: set[str] | None = None,
    ) -> dict[str, Any]:
        """Execute via the persistent worker, restarting if config changed.

        Compares this call's reload-field values against those the live worker
        was spawned with (see :func:`_reload_changes`). If any differs or is
        unknown (or the script path changed), the existing worker is stopped
        and a new one is created. A tool that declares fewer reload fields than
        the one that spawned the worker reuses it when the fields it does
        declare match and the rest are opted in for that toolkit
        (``_SHARED_RELOAD_FIELDS``); otherwise the worker is replaced. On the
        very first call the worker is lazily created.

        Args:
            input_dict (dict[str, Any]): JSON-serializable input for the standalone script.
            script_path (Path | None): Override the default standalone script.
            verbose (int): Verbosity level on the 0/1/2/3 scale. ``PROTO_WORKER_VERBOSE``
                env var acts as a global ceiling override (``max(verbose, env)``).
                Effective level >= 3 makes the worker's drain thread mirror untagged
                subprocess stderr to the parent's ``sys.stderr``.
            timeout (int | None): Maximum seconds to wait.
            reload_on (set[str] | None): Config field names that trigger worker restart on change.
        """
        self._ensure_env()
        if device := input_dict.get("device"):
            input_dict = {**input_dict, "device": self._resolve_device(device)}
        sp = script_path or self.script_path
        # ``reload_on is None`` = caller isn't driving reload tracking; don't
        # compare against or overwrite the tracked state. Empty set still tracks.
        track_reload = reload_on is not None
        reload_params = {k: input_dict.get(k) for k in (reload_on or set())} if track_reload else None

        # Latch gpu_only / pin_visible_devices for later dispatches and the eviction callback.
        _invocation = _current_tool_invocation.get() or {}
        if _invocation.get("gpu_only"):
            self._gpu_only = True
        if _dispatch_pins_worker():
            self._pin_visible_devices = True

        # A live worker spawned with the other visibility would read local cuda:0 as the wrong GPU (or
        # see GPUs it must not); respawn it with the visibility this dispatch needs.
        if (
            self._worker is not None
            and getattr(self, "_worker_pinned", self._pin_visible_devices) != self._pin_visible_devices
        ):
            set_substatus("Restarting worker")
            self._worker.stop()
            self._worker = None

        # Pinned workers have a fixed CUDA_VISIBLE_DEVICES and cannot move in-process; respawn on a device change.
        if self._worker is not None and self._pin_visible_devices:
            requested_device = input_dict.get("device", "")
            if _device_change_needed(self.device, requested_device):
                set_substatus("Restarting worker")
                self._worker.stop()
                self._worker = None

        if self._worker is not None:
            script_changed = self._worker.script_path != sp
            changes = (
                _reload_changes(
                    self._reload_params,
                    reload_params,
                    input_dict,
                    shared_fields=_SHARED_RELOAD_FIELDS.get(self.toolkit, frozenset()),
                )
                if reload_params is not None
                else {}
            )
            if script_changed or changes:
                if changes:
                    logger.info(
                        "Config changed (%s) for %s, restarting worker",
                        ", ".join(f"{k}: {old!r} → {new!r}" for k, (old, new) in sorted(changes.items())),
                        self.toolkit,
                    )
                set_substatus("Restarting worker")
                self._worker.stop()
                self._worker = None

        # The tracked values describe what the live worker was spawned with, so they are set only when one is
        # about to spawn; a reused worker keeps them, even when the reusing tool declares a narrower set.
        if self._worker is None:
            self._reload_params = dict(reload_params) if reload_params is not None else {}

        instance_name = self._device_manager_name()

        if self._worker is None:
            # Request device from DeviceManager
            device = input_dict.get("device", "cpu")
            device_manager = DeviceManager.get_instance()

            # Eviction callback - sends to_device directly to avoid lock ordering deadlock
            def eviction_callback(action: str) -> None:
                if action == "cpu":
                    # gpu_only/pinned tools can't be CPU-offloaded in-process; kill the worker (next dispatch respawns).
                    if self._gpu_only or self._pin_visible_devices:
                        worker = self._worker
                        self._worker = None
                        if worker is not None:
                            logger.warning(
                                "Evicting %s %s: killing worker (in-process CPU "
                                "offload not supported; fresh worker spawns on next "
                                "dispatch).",
                                "gpu_only tool" if self._gpu_only else "pinned tool",
                                self.toolkit,
                            )
                            worker.stop()  # never raises
                        self.device = "cpu"
                        return
                    worker = self._worker
                    if worker is not None:
                        command = {"command": "to_device", "device": "cpu"}
                        try:
                            result = worker.send(command, timeout=DEVICE_MOVE_TIMEOUT)
                            if not result.get("success", False):
                                logger.warning(
                                    "Worker to_device(cpu) returned success=False during eviction: %s",
                                    result,
                                )
                        except Exception as e:
                            logger.error("Failed to move worker to cpu during eviction: %s", e)
                            raise
                    self.device = "cpu"
                elif action == "shutdown":
                    # Stop worker directly to avoid lock ordering deadlock with shutdown()
                    worker = self._worker
                    self._worker = None
                    if worker is not None:
                        worker.stop()  # never raises

            allocated_device = device_manager.request_device(
                toolkit=self.toolkit,
                instance_name=instance_name,
                device=device,
                eviction_callback=eviction_callback,
            )

            # Track the logical device; a pinned worker places on its local cuda:0..N-1, otherwise the logical device.
            self.device = allocated_device
            input_dict["device"] = (
                _local_visible_device(allocated_device) if self._pin_visible_devices else allocated_device
            )

            set_substatus("Starting worker")
            # Latch effective verbose (max of config.verbose and PROTO_WORKER_VERBOSE) on the worker.
            effective_verbose = max(int(verbose), verbose_level_from_env())
            self._worker = PersistentWorker(
                toolkit=self.toolkit,
                env_path=self.env_path,
                script_path=sp,
                device=self.device,
                tool_env_vars=self._tool_env_vars,
                verbose=effective_verbose,
                env_overrides=self._env_overrides,
                pin_visible_devices=self._pin_visible_devices,
            )
            self._worker_pinned = self._pin_visible_devices
        else:
            # Live worker that needs no physical-device change (pinned ones that do were respawned above).
            device_manager = DeviceManager.get_instance()
            requested_device = input_dict.get("device", "")

            # Non-pinned workers move in-process; pinned workers never reach here with a pending change.
            if not self._pin_visible_devices and _device_change_needed(self.device, requested_device):
                self._to(requested_device)

            # Update last-used timestamp on each dispatch
            device_manager.update_last_used(instance_name)

            # Worker placement target: a pinned worker's local cuda:0..N-1, otherwise the resolved logical device.
            input_dict["device"] = _local_visible_device(self.device) if self._pin_visible_devices else self.device

        # Apply warm-up timeout for first use of this config combination
        effective_timeout = self._apply_warmup_timeout(timeout, reload_params)

        set_substatus(f"Running {self.toolkit}")
        # _mark_warmup_complete only runs after a successful send(); a raising
        # send() short-circuits it, so a failed run never marks warmup complete.
        result = self._worker.send(input_dict, timeout=effective_timeout)
        if reload_params is not None:
            self._mark_warmup_complete(reload_params)
        return result

    # ------------------------------------------------------------------
    # One-shot execution
    # ------------------------------------------------------------------
    def _run_oneshot(
        self,
        input_dict: dict[str, Any],
        *,
        script_path: Path | None = None,
        verbose: int = 0,
        timeout: int | None = None,
        pin_visible_devices: bool = False,
    ) -> dict[str, Any]:
        """Run in an ephemeral subprocess (no persistent worker).

        Writes *input_dict* to a temp JSON file, invokes the venv's Python on
        *script_path* with the input/output paths as arguments, reads the
        output JSON, and converts ``subprocess.TimeoutExpired`` to
        ``TimeoutError``.

        Subprocess stderr is always piped and demultiplexed by a daemon drain
        thread that calls :func:`proto_tools.utils.persistent_worker._drain_subprocess_stderr`.
        Tagged JSON log lines flow back to the parent's
        ``proto_tools.worker.{toolkit}.*`` logger; untagged lines accumulate in
        a bounded ring buffer used for crash context, and are also teed to the
        parent's stderr at verbose level >= 3.

        stdout is ``DEVNULL`` at levels 0/1/2 (one-shot uses files for IPC, not
        stdout), and inherited (``None``) at level 3 so library prints surface.

        Args:
            input_dict (dict[str, Any]): JSON-serializable input for the standalone script.
            script_path (Path | None): Override the default standalone script.
            verbose (int): Verbosity level on the 0-3 scale; see :class:`BaseConfig`.
                ``PROTO_WORKER_VERBOSE`` env var acts as a global ceiling override.
            timeout (int | None): Maximum seconds to wait.
            pin_visible_devices (bool): Spawn the subprocess seeing only ``device``'s physical GPU(s),
                which it addresses as local ``cuda:0..N-1`` (as a pinned persistent worker does).
        """
        self._ensure_env()
        sp = script_path or self.script_path
        device = input_dict.get("device", self.device)
        if pin_visible_devices:
            input_dict = {**input_dict, "device": _local_visible_device(device)}
        # Effective level = max(per-call config, env-var ceiling).
        effective_verbose = max(int(verbose), verbose_level_from_env())
        inherit_stdout = effective_verbose >= 3
        raw_tee = effective_verbose >= 3
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "input.json"
            output_path = Path(tmp) / "output.json"

            with open(input_path, "w") as f:
                json.dump(input_dict, f)

            # Sets CUDA_VISIBLE_DEVICES based on device string
            env = _build_subprocess_env(
                device,
                tool_env_path=self.env_path,
                tool_env_vars=self._tool_env_vars,
                toolkit=self.toolkit,
                pin_visible_devices=pin_visible_devices,
            )
            env["TOOL_VENV_PATH"] = str(self.env_path)
            python_exe = str(self.env_path / "bin" / "python")

            if effective_verbose >= 1:
                logger.info(
                    "Running %s (one-shot) with device=%s",
                    sp.name,
                    device,
                )

            # Apply warm-up timeout for first use of this config
            effective_timeout = self._apply_warmup_timeout(timeout)

            # Show a spinner only when no tool-level progress bar is active
            # (tools like ESMFold show a bar for batch iteration)
            show_spinner = not has_active_progress_bar()
            display_name = get_current_tool_function() or self.toolkit
            pbar = progress_bar(
                total=1,
                desc=f"Running {display_name}",
                bar_format="{desc} [{elapsed}]",
                show_bar=False,
                disable=not show_spinner,
            )

            ring_buffer: collections.deque[str] = collections.deque(maxlen=_stderr_buffer_lines())
            parent_logger = logging.getLogger(f"proto_tools.worker.{self.toolkit}")
            _apply_verbose_to_console_handlers(effective_verbose)
            cmd = [python_exe, str(sp), str(input_path), str(output_path)]

            try:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    text=True,
                    bufsize=1,  # line-buffered so the drain thread sees lines promptly
                    stdout=None if inherit_stdout else subprocess.DEVNULL,
                    stderr=subprocess.PIPE,  # always PIPE so the drain thread can demux tagged JSON
                    start_new_session=True,  # separate process group so timeouts can SIGKILL grandchildren
                )
                assert proc.stderr is not None  # PIPE guarantees this
                drain_thread = threading.Thread(
                    target=_drain_subprocess_stderr,
                    args=(proc.stderr, parent_logger, ring_buffer, raw_tee),
                    daemon=True,
                )
                drain_thread.start()

                deadline = ProgressDeadline(
                    effective_timeout, _download_dirs(self.toolkit, env, self.env_path), label=self.toolkit
                )
                try:
                    rc = deadline.wait_process(proc)
                except subprocess.TimeoutExpired:
                    # killpg, not proc.kill, so grandchildren don't orphan with live CUDA handles.
                    with suppress(OSError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        with suppress(OSError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        with suppress(Exception):
                            proc.wait(timeout=5)
                    raise TimeoutError(
                        f"{self.toolkit}: timed out after {effective_timeout}s{deadline.timeout_note()}"
                    ) from None
                finally:
                    drain_thread.join(timeout=2)

                if rc != 0:
                    tail = " | ".join(ring_buffer) or "<no stderr>"
                    logger.error(
                        "Tool %s failed (exit %d):\n%s",
                        self.toolkit,
                        rc,
                        tail,
                    )
                    raise subprocess.CalledProcessError(rc, cmd, stderr=tail)

                pbar.update(1)
            finally:
                pbar.close()

            with open(output_path) as f:
                result = json.load(f)
                self._mark_warmup_complete({})
                return result  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Venv management
    # ------------------------------------------------------------------
    @staticmethod
    def _get_tool_envs_root() -> Path:
        """Return ``PROTO_HOME/proto_tool_envs/``.

        Always uses ``PROTO_HOME`` regardless of install mode; raises if too deep
        for conda's 255-byte binary-relocation limit (set a shorter ``PROTO_HOME``).
        See :func:`~.proto_home.get_proto_home`.
        """
        from proto_tools.utils.proto_home import get_proto_home

        root = get_proto_home() / "proto_tool_envs"
        if len(str(root)) > MAX_TOOL_ENVS_ROOT_LEN:
            raise RuntimeError(
                f"PROTO_HOME is too deep for conda's binary-relocation limit: {root} "
                f"exceeds {MAX_TOOL_ENVS_ROOT_LEN} chars and would corrupt env binaries. "
                f"Set PROTO_HOME to a shorter path."
            )
        return root

    @staticmethod
    def _get_micromamba_root() -> Path:
        """Return ``PROTO_HOME/.micromamba/``.

        Always uses ``PROTO_HOME`` regardless of install mode.
        See :func:`~.proto_home.get_proto_home`.
        """
        from proto_tools.utils.proto_home import get_proto_home

        return get_proto_home() / ".micromamba"

    @staticmethod
    def _configure_micromamba_root(mamba_root: Path) -> None:
        """Write proto-tools' settings into its private micromamba root's config, keeping any others.

        On macOS packages are copied into each env, not hardlinked from the package cache. The macOS
        loader can resolve a hardlinked program to its path in the cache, where the libraries it finds
        relative to itself do not exist, so ``uv`` would fail to start at random.
        """
        condarc = mamba_root / "condarc"
        settings = {"register_envs": "false"}
        if platform.system() == "Darwin":
            settings["always_copy"] = "true"
        try:
            mamba_root.mkdir(parents=True, exist_ok=True)
            existing = condarc.read_text() if condarc.exists() else ""
            kept = [line for line in existing.splitlines() if line.split(":")[0].strip() not in settings]
            content = "\n".join([*kept, *(f"{key}: {value}" for key, value in settings.items())]) + "\n"
            if content != existing:
                condarc.write_text(content)
        except OSError as e:
            logger.warning("Could not configure micromamba root at %s: %s", mamba_root, e)

    @staticmethod
    def _is_managed_env_registration(path: Path, managed_roots: tuple[Path, ...]) -> bool:
        """Return whether ``path`` is under a proto-tools managed env root."""
        try:
            resolved = path.expanduser().resolve(strict=False)
        except OSError:
            return False
        return any(resolved == root or root in resolved.parents for root in managed_roots)

    @staticmethod
    def _cleanup_registered_micromamba_envs() -> None:
        """Remove proto-tools managed envs from conda's global registry."""
        registry = Path.home() / ".conda" / "environments.txt"
        if not registry.exists():
            return

        # Registrations under these roots are envs proto-tools manages
        managed_roots = (
            ToolInstance._get_tool_envs_root().resolve(strict=False),
            ToolInstance._get_foundation_env_path().resolve(strict=False),
        )
        # Read the registry, keeping line endings so kept lines are written back unchanged
        try:
            lines = registry.read_text().splitlines(keepends=True)
        except OSError as e:
            logger.warning("Could not read conda environment registry at %s: %s", registry, e)
            return

        # Drop managed env registrations; keep comments, blank lines and every other env
        kept = []
        removed = 0
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                env_path = Path(stripped)
                if ToolInstance._is_managed_env_registration(env_path, managed_roots):
                    removed += 1
                    continue
            kept.append(line)

        # Leave the file untouched when nothing was removed
        if removed == 0:
            return

        # Write a per-process temp file, then rename it over the registry so readers never see a partial file
        tmp_registry = registry.with_name(f"{registry.name}.{os.getpid()}.tmp")
        try:
            tmp_registry.write_text("".join(kept))
            tmp_registry.replace(registry)
            logger.info("Removed %d proto-tools env registrations from %s", removed, registry)
        except OSError as e:
            logger.warning("Could not update conda environment registry at %s: %s", registry, e)
            # Remove the temp file if the write or rename failed
            with suppress(OSError):
                tmp_registry.unlink()

    @staticmethod
    @contextmanager
    def _staged_micromamba(mamba_root: Path) -> Generator[Path, None, None]:
        """Extract into a staging directory, then put the binary in place in one step.

        ``bin/micromamba`` must never be visible at its final path while it is still being written:
        another process that finds it there runs it, and executing a file an extraction still holds
        open fails with ``ETXTBSY`` ("Text file busy"). Only a rename makes the binary appear
        complete-or-not-at-all, which is what lets the unlocked fast path in ``_ensure_micromamba``
        trust ``exists()``. The file lock stops concurrent downloads; this is what makes a concurrent
        *reader* safe.

        Args:
            mamba_root (Path): ``PROTO_HOME/.micromamba``, which must already exist; staging is a
                directory inside it, so the rename stays on one filesystem.

        Returns:
            Generator[Path, None, None]: Yields the directory to extract ``bin/micromamba`` into.
        """
        final = mamba_root / "bin" / "micromamba"
        staging = Path(tempfile.mkdtemp(dir=mamba_root, prefix=".staging."))
        try:
            yield staging
            extracted = staging / "bin" / "micromamba"
            if not extracted.is_file():
                raise RuntimeError(f"micromamba extraction produced no binary at {extracted}")
            extracted.chmod(0o755)
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(extracted, final)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    @staticmethod
    def _ensure_micromamba() -> Path:
        """Ensure micromamba is installed, download if missing.

        Uses a file lock to prevent concurrent downloads when multiple
        processes (e.g. pytest-xdist workers) race to install micromamba.
        The binary is renamed into place (``_staged_micromamba``), so a
        process that sees it can always run it.

        Returns:
            Path: Path to micromamba binary.
        """
        mamba_root = ToolInstance._get_micromamba_root()
        mamba_bin = mamba_root / "bin" / "micromamba"

        # Executable, not merely present: a PROTO_HOME written before the binary was renamed into
        # place can hold one that was never chmod'd, and trusting its existence would keep handing
        # out a file nothing can run. Anything unusable is replaced below.
        if os.access(mamba_bin, os.X_OK):
            ToolInstance._configure_micromamba_root(mamba_root)
            ToolInstance._cleanup_registered_micromamba_envs()
            return mamba_bin

        # File lock prevents concurrent downloads from parallel processes
        from filelock import FileLock

        mamba_root.mkdir(parents=True, exist_ok=True)
        lock = FileLock(mamba_root / ".install.lock", timeout=300)
        with lock:
            # Re-check after acquiring lock - another process may have installed it
            ToolInstance._configure_micromamba_root(mamba_root)
            ToolInstance._cleanup_registered_micromamba_envs()
            if os.access(mamba_bin, os.X_OK):
                return mamba_bin

            # Holding the lock, so any staging directory left here belongs to a process that died
            # before it could clean up (SIGKILL skips the ``finally``). Nothing reads these, but
            # each holds a partial ~19 MB binary, so they are swept rather than left to pile up.
            for stale in mamba_root.glob(".staging.*"):
                shutil.rmtree(stale, ignore_errors=True)

            logger.info("Downloading micromamba to %s...", mamba_root)

            system = platform.system()
            arch = platform.machine()

            if system == "Linux":
                if arch == "x86_64":
                    platform_id = "linux-64"
                elif arch == "aarch64" or arch == "arm64":
                    platform_id = "linux-aarch64"
                else:
                    raise RuntimeError(f"Unsupported Linux architecture: {arch}")
            elif system == "Darwin":  # macOS
                if arch == "x86_64":
                    platform_id = "osx-64"
                elif arch == "arm64":
                    platform_id = "osx-arm64"
                else:
                    raise RuntimeError(f"Unsupported macOS architecture: {arch}")
            else:
                raise RuntimeError(f"Unsupported operating system: {system} (arch: {arch})")

            # Pin the fallback to 2.x: macOS 1.x builds use SecureTransport, which ignores MAMBA_SSL_VERIFY
            # and custom CA bundles, so it can't be pointed at a proxy's CA the way the OpenSSL backend can.
            urls = [
                f"https://micro.mamba.pm/api/micromamba/{platform_id}/latest",
                f"https://conda.anaconda.org/conda-forge/{platform_id}/micromamba-2.8.1-0.tar.bz2",
            ]
            last_err: Exception | None = None
            set_substatus("Downloading micromamba")
            for url in urls:
                # Attempt 1: curl + tar subprocess (fast, well-tested)
                try:
                    result = subprocess.run(
                        ["curl", "-Ls", "--retry", "2", "--retry-delay", "3", url],
                        check=True,
                        capture_output=True,
                    )
                    with ToolInstance._staged_micromamba(mamba_root) as staged:
                        subprocess.run(
                            ["tar", "-xvj", "-C", str(staged), "bin/micromamba"],
                            input=result.stdout,
                            check=True,
                            capture_output=True,
                        )
                    logger.info("Micromamba installed successfully from %s", url)
                    return mamba_bin
                # OSError and RuntimeError cover the staging step as well as curl/tar, so a publish that
                # cannot complete still falls through to the fallback and the other URL instead of
                # aborting the whole bootstrap.
                except (subprocess.CalledProcessError, OSError, RuntimeError) as e:
                    logger.info("curl/tar download failed (%s), trying urllib fallback", e)

                # Attempt 2: Python stdlib fallback (no external deps required)
                try:
                    import io
                    import tarfile as _tarfile
                    import urllib.request as _urllib_request

                    with _urllib_request.urlopen(url, timeout=120) as resp:  # noqa: S310
                        data = resp.read()
                    with (
                        ToolInstance._staged_micromamba(mamba_root) as staged,
                        _tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as tar,
                    ):
                        tar.extract(tar.getmember("bin/micromamba"), path=str(staged), filter="data")
                    logger.info("Micromamba installed via urllib fallback from %s", url)
                    return mamba_bin
                except Exception as e:
                    last_err = e
                    logger.warning("Failed to download micromamba from %s: %s", url, e)
                    continue
            raise RuntimeError(f"Failed to download/extract micromamba from all sources: {last_err}")

    # ============================================================================
    # Foundation environment - shared system tools for all standalone envs
    # ============================================================================

    @staticmethod
    def _get_foundation_env_path() -> Path:
        """Return ``PROTO_HOME/.foundation_env/``."""
        from proto_tools.utils.foundation_env import foundation_env_path

        return foundation_env_path()

    @staticmethod
    def _ensure_foundation_env() -> Path | None:
        """Ensure a foundation environment is available, or confirm host satisfies it.

        The foundation env is a shared micromamba environment at
        ``PROTO_HOME/.foundation_env/`` containing git, curl, make, cmake,
        pkg-config, binutils, gcc, and gxx from conda-forge
        (``foundation_env.FOUNDATION_TOOLS`` plus the compilers). Standalone tool
        setup scripts get its ``bin/`` prepended to PATH so they can compile and
        download regardless of the host system. An existing env missing one of
        those tools (built before it was added) has the missing packages installed.

        Skipped entirely when the host already provides every one of those tools at
        a recent enough version — see ``foundation_env.host_has_foundation_tools``.
        Override with ``PROTO_USE_FOUNDATION_ENV=1`` to force-install or ``=0``
        to force-skip (without probing).

        Uses a file lock to prevent concurrent creation when multiple processes
        race to set up the foundation env.

        Returns:
            Path | None: Path to the foundation env root, or ``None`` if the
                host satisfies the contract and creation was skipped.
        """
        from proto_tools.utils.foundation_env import (
            FOUNDATION_TOOLS,
            MIN_FOUNDATION_GCC,
            host_has_foundation_tools,
            missing_foundation_packages,
        )

        override = os.environ.get("PROTO_USE_FOUNDATION_ENV")
        if override == "0":
            logger.debug("PROTO_USE_FOUNDATION_ENV=0 — skipping foundation env")
            return None
        if override != "1" and host_has_foundation_tools():
            logger.debug("Host provides foundation tools — skipping foundation env")
            return None

        foundation_path = ToolInstance._get_foundation_env_path()
        marker = foundation_path / ".ready"

        if marker.exists() and not missing_foundation_packages(foundation_path):
            return foundation_path

        from filelock import FileLock

        # Only create parent dir - micromamba create needs the prefix to not
        # exist (or be a valid conda env). The lock file lives in the parent.
        foundation_path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(foundation_path.parent / ".foundation_env.lock", timeout=600)
        with lock:
            # Re-check after acquiring lock - another process may have created it
            missing = missing_foundation_packages(foundation_path) if marker.exists() else None
            if missing == []:
                return foundation_path

            mamba_bin = ToolInstance._ensure_micromamba()
            mamba_root = ToolInstance._get_micromamba_root()
            mamba_env = {**os.environ, "MAMBA_ROOT_PREFIX": str(mamba_root)}

            if missing:
                logger.info("Adding %s to foundation environment at %s...", ", ".join(missing), foundation_path)
                set_substatus("Updating foundation environment")
                try:
                    subprocess.run(
                        [str(mamba_bin), "install", "-y", "-p", str(foundation_path), *missing, "-c", "conda-forge"],
                        check=True,
                        capture_output=True,
                        env=mamba_env,
                    )
                except subprocess.CalledProcessError as e:
                    detail = ToolInstance._called_process_detail(e)
                    logger.error("Failed to update foundation environment:\n%s", detail)
                    raise RuntimeError(
                        f"foundation_env: micromamba install {' '.join(missing)} failed at {foundation_path} "
                        f"(exit {e.returncode}): {' | '.join(detail.splitlines()) or '<no stderr>'}"
                    ) from e
                return foundation_path

            logger.info("Creating foundation environment at %s...", foundation_path)
            set_substatus("Setting up foundation environment (git, curl, gcc)")

            # Pin to MIN_FOUNDATION_GCC as a floor - keeps the installed env at
            # least as new as the threshold we accept on the host, so behavior
            # matches whether tools fall through to the host or use this env.
            gcc_pin = f"gcc>={MIN_FOUNDATION_GCC}"
            gxx_pin = f"gxx>={MIN_FOUNDATION_GCC}"
            try:
                subprocess.run(
                    [
                        str(mamba_bin),
                        "create",
                        "-y",
                        "-p",
                        str(foundation_path),
                        *FOUNDATION_TOOLS.values(),
                        gcc_pin,
                        gxx_pin,
                        "-c",
                        "conda-forge",
                    ],
                    check=True,
                    capture_output=True,
                    env=mamba_env,
                )
            except subprocess.CalledProcessError as e:
                detail = ToolInstance._called_process_detail(e)
                logger.error("Failed to create foundation environment:\n%s", detail)
                raise RuntimeError(
                    f"foundation_env: micromamba create failed at {foundation_path} (exit {e.returncode}): "
                    f"{' | '.join(detail.splitlines()) or '<no stderr>'}"
                ) from e

            marker.touch()
            logger.info("Foundation environment ready at %s", foundation_path)
            return foundation_path

    @staticmethod
    def _validate_python_version(version_str: str, source: str) -> str:
        """Validate `major.minor[.patch]` with major == 3, minor >= 8.

        Args:
            version_str (str): The version string to validate.
            source (str): Context for error messages (file path, key, etc.).

        Returns:
            str: The version string unchanged on success.

        Raises:
            ValueError: If format is invalid, components are not integers, or version < 3.8.
        """
        parts = version_str.split(".")
        if len(parts) not in (2, 3):
            raise ValueError(
                f"Invalid Python version format in {source}: '{version_str}'. "
                f"Expected format: '3.11' or '3.11.5' (major.minor or major.minor.patch)"
            )
        try:
            major = int(parts[0])
            minor = int(parts[1])
            if len(parts) == 3:
                _ = int(parts[2])  # Validate patch is numeric
        except ValueError:
            raise ValueError(
                f"Invalid Python version in {source}: '{version_str}'. Version components must be integers."
            ) from None
        if major != 3 or minor < 8:
            raise ValueError(f"Unsupported Python version in {source}: '{version_str}'. Requires Python 3.8 or higher.")
        return version_str

    @staticmethod
    def _validate_uv_version(version_str: str, source: str) -> str:
        """Validate a ``major.minor.patch`` uv release version.

        Args:
            version_str (str): The version string to validate.
            source (str): Context for error messages (file path, key, etc.).

        Returns:
            str: The version string unchanged on success.

        Raises:
            ValueError: If the version is not three integer components.
        """
        parts = version_str.split(".")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            raise ValueError(
                f"Invalid uv version format in {source}: '{version_str}'. "
                f"Expected format: '{UV_VERSION}' (major.minor.patch)"
            )
        return version_str

    @staticmethod
    def _parse_keyed_versions(
        content: str,
        platform_key: str,
        source: str,
        *,
        file_name: str,
        example: str,
        validate: Callable[[str, str], str],
    ) -> str:
        """Parse a keyed version file and resolve it for the given platform.

        Shared by ``python_version.txt`` and ``uv_version.txt``. Format: keyed
        lines `key: value` with a required `default` key and optional platform
        overrides. Comments (`#` to end of line) and blank lines are ignored.
        Whitespace around `:` is stripped; keys are lowercased.

        Three-tier lookup, most specific wins:
            1. Exact platform key (e.g. ``linux-aarch64``)
            2. OS-only key (e.g. ``linux``)
            3. ``default`` (required catch-all)

        Args:
            content (str): Raw file contents.
            platform_key (str): Lookup key for the current platform, formatted as
                ``f"{platform.system().lower()}-{platform.machine()}"`` (e.g.
                ``"linux-aarch64"``).
            source (str): File path or other identifier used in error messages.
            file_name (str): Name of the version file, used in error messages.
            example (str): Example version value, used in error messages.
            validate (Callable[[str, str], str]): Validates one value, given the value
                and an error-message context; returns it unchanged or raises ``ValueError``.

        Returns:
            str: The resolved version string.

        Raises:
            ValueError: If the file is empty after stripping comments, contains a
                line without ``:``, has duplicate keys, is missing the required
                ``default`` key, or any value fails validation.
        """
        versions: dict[str, str] = {}
        # Parse each `key: value` line, stripping comments and skipping blank lines
        for raw_line in content.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError(
                    f"Invalid line in {source}: '{line}'. "
                    f"Expected 'key: value' format (e.g., 'default: {example}', 'linux-aarch64: {example}')."
                )
            # Split on the first colon and lowercase the key
            key, _, value = line.partition(":")
            key = key.strip().lower()
            value = value.strip()
            if not key:
                raise ValueError(f"Invalid line in {source}: '{line}'. Empty key before ':'.")
            if key in versions:
                raise ValueError(f"Duplicate key '{key}' in {source}.")
            # Validate each value as it is read so errors name the offending key
            versions[key] = validate(value, f"{source} (key '{key}')")

        # Require at least one entry, and a default to fall back to
        if not versions:
            raise ValueError(
                f"{file_name} at {source} has no entries after stripping comments and "
                f"blank lines. Expected at least 'default: <version>'."
            )

        if "default" not in versions:
            raise ValueError(
                f"{file_name} at {source} is missing required 'default' key. "
                f"Every {file_name} must declare a default version like 'default: {example}'."
            )

        # Three-tier lookup: most specific wins.
        if platform_key in versions:
            return versions[platform_key]
        # Fall back to the OS-only key (e.g. linux), then the default
        os_key = platform_key.partition("-")[0]
        if os_key and os_key in versions:
            return versions[os_key]
        return versions["default"]

    @staticmethod
    def _parse_python_version(content: str, platform_key: str, source: str) -> str:
        """Parse python_version.txt content and resolve for the given platform.

        See :meth:`_parse_keyed_versions` for the format.

        Args:
            content (str): Raw file contents.
            platform_key (str): Lookup key for the current platform (e.g. ``"linux-aarch64"``).
            source (str): File path or other identifier used in error messages.

        Returns:
            str: The resolved Python version string (e.g. ``"3.11"``).

        Raises:
            ValueError: If the content is malformed or a version fails validation.
        """
        return ToolInstance._parse_keyed_versions(
            content,
            platform_key,
            source,
            file_name="python_version.txt",
            example="3.11",
            validate=ToolInstance._validate_python_version,
        )

    def _get_python_version(self) -> str:
        """Get Python version for this tool from python_version.txt.

        Every tool with a ``standalone/`` directory must ship a
        ``standalone/python_version.txt`` that pins its Python version. A
        missing file is a hard error — see :meth:`_parse_python_version` for
        the format spec, including per-platform overrides.

        Returns:
            str: The resolved Python version string (e.g. ``"3.12"``).

        Raises:
            FileNotFoundError: If ``standalone/python_version.txt`` is missing.
            RuntimeError: If the file exists but cannot be read.
            ValueError: If the file content is malformed (see ``_parse_python_version``).
        """
        version_file = self.setup_script.parent / "python_version.txt"
        if not version_file.exists():
            raise FileNotFoundError(
                f"Tool {self.toolkit!r} is missing required standalone/python_version.txt "
                f"at {version_file}. Every tool must pin its Python version explicitly. "
                f"Create the file with a single line like 'default: 3.12'. "
                f"See notes/tool-environments.md for the format."
            )
        try:
            content = version_file.read_text()
        except Exception as e:
            raise RuntimeError(f"Failed to read {version_file} for tool '{self.toolkit}': {e}") from e
        platform_key = f"{platform.system().lower()}-{platform.machine()}"
        return self._parse_python_version(content, platform_key, str(version_file))

    def _get_uv_version(self) -> str:
        """Get the uv version this tool's env is created with.

        ``standalone/uv_version.txt`` is optional: a tool ships one only when its
        build needs a different uv than :data:`UV_VERSION`. Same keyed format as
        ``python_version.txt`` (see :meth:`_parse_keyed_versions`).

        Returns:
            str: The resolved uv version string (e.g. ``"0.12.19"``).

        Raises:
            RuntimeError: If the file exists but cannot be read.
            ValueError: If the file content is malformed.
        """
        version_file = self.setup_script.parent / "uv_version.txt"
        if not version_file.exists():
            return UV_VERSION
        try:
            content = version_file.read_text()
        except Exception as e:
            raise RuntimeError(f"Failed to read {version_file} for tool '{self.toolkit}': {e}") from e
        platform_key = f"{platform.system().lower()}-{platform.machine()}"
        return self._parse_keyed_versions(
            content,
            platform_key,
            str(version_file),
            file_name="uv_version.txt",
            example=UV_VERSION,
            validate=self._validate_uv_version,
        )

    _HELPER_ARTIFACTS = frozenset({"standalone_helpers", "standalone_helpers.sh", "standalone_helpers.py"})

    _purged_helper_dirs: ClassVar[set[Path]] = set()

    def _purge_legacy_helper_copies(self) -> None:
        """Remove helper copies that older proto_tools versions wrote next to the standalone script.

        The persistent worker is protected by ``_prepend_helpers_dir_to_sys_path``, but
        ``_run_oneshot`` execs the script directly with no bootstrap, so CPython pins
        ``sys.path[0]`` to the script's directory and a leftover copy there outranks the
        published one. One-shot is the default path for a plain ``run_*()`` call, so the
        leftovers have to go rather than be out-ranked.

        Best-effort and once per directory per process: a read-only tree cannot be cleaned,
        and the warning names the command that fixes it.
        """
        directory = self.script_path.parent
        if directory in self._purged_helper_dirs:
            return
        self._purged_helper_dirs.add(directory)
        for name in self._HELPER_ARTIFACTS:
            stale = directory / name
            if not stale.exists():
                continue
            try:
                if stale.is_dir():
                    shutil.rmtree(stale)
                else:
                    stale.unlink()
            except OSError as e:
                logger.warning(
                    "Could not remove stale helper copy %s (%s); remove it with `rm -rf %s`", stale, e, stale
                )

    @staticmethod
    def _has_valid_standalone(standalone_dir: Path) -> bool:
        """Check that a standalone/ directory contains a setup.sh or runnable script."""
        if (standalone_dir / "setup.sh").is_file():
            return True
        return any((standalone_dir / name).is_file() for name in ("inference.py", "run.py"))

    @classmethod
    def _cleanup_stale_standalone_dirs(cls, tools_dir: Path | None = None) -> None:
        """Remove orphaned standalone helper artifacts left after tool category moves.

        When a tool moves between categories, git removes tracked files but
        gitignored runtime copies (standalone_helpers/, standalone_helpers.sh)
        persist at the old path. This detects and removes those phantom dirs.
        Only ever run on the proto_tools tools dir, never on an out-of-tree
        toolkit's repository.
        """
        if tools_dir is None:
            tools_dir = Path(__file__).parent.parent / "tools"

        for standalone_dir in list(tools_dir.rglob("standalone")):
            if not standalone_dir.is_dir():
                continue
            if cls._has_valid_standalone(standalone_dir):
                continue
            contents = {p.name for p in standalone_dir.iterdir()}
            if contents - cls._HELPER_ARTIFACTS - {"__pycache__"}:
                continue

            tool_dir = standalone_dir.parent
            logger.info(
                "Removing stale standalone helpers at %s (tool was likely moved to a different category)",
                standalone_dir,
            )
            shutil.rmtree(standalone_dir, ignore_errors=True)

            if tool_dir.exists():
                remaining = set(tool_dir.iterdir())
                if not remaining or remaining == {tool_dir / "__pycache__"}:
                    shutil.rmtree(tool_dir, ignore_errors=True)

    @classmethod
    def _find_tool_dir(cls, toolkit: str) -> Path | None:
        """Return the directory of a standalone toolkit, packaged or out-of-tree, or None if unknown.

        Packaged toolkits come from the cached scan of ``proto_tools/tools/``; the registry is read
        only for a name that scan does not know, so resolving a packaged toolkit never touches it.
        """
        packaged = cls._get_tool_dirs().get(toolkit)
        if packaged is not None:
            return packaged
        spec = cls._external_toolkit_spec(toolkit)
        return spec.toolkit_dir if spec is not None else None

    @classmethod
    def _external_toolkit_spec(cls, toolkit: str) -> "ToolSpec | None":
        """Return a registered tool from the out-of-tree toolkit named ``toolkit``, or None.

        Only toolkits with a ``standalone/`` dir count. Read from the registry on each call, so a
        toolkit is visible as soon as its package is imported and nothing needs invalidating.
        """
        # Lazy import to avoid circular dep: tool_registry imports tool_instance
        from proto_tools.tools.tool_registry import ToolRegistry

        return next(
            (
                spec
                for spec in list(ToolRegistry._registry.values())
                if spec.toolkit_dir.name == toolkit and spec.is_external and spec.has_standalone_env
            ),
            None,
        )

    @classmethod
    def _get_tool_dirs(cls) -> dict[str, Path]:
        """Return a ``{toolkit: dir_path}`` mapping for the standalone tools under ``proto_tools/tools/``.

        The mapping is computed once (single ``rglob``) and cached for the
        lifetime of the process. Phantom directories (stale helper copies
        without setup.sh or scripts) are filtered out and cleaned up.
        """
        # Return the cached mapping after the first scan
        if cls._tool_dir_cache is not None:
            return cls._tool_dir_cache

        # Collect each toolkit dir whose standalone/ has a setup.sh or runnable script
        tools_dir = Path(__file__).parent.parent / "tools"
        candidates: dict[str, list[Path]] = {}
        for standalone_dir in tools_dir.rglob("standalone"):
            if not standalone_dir.is_dir():
                continue
            if cls._has_valid_standalone(standalone_dir):
                candidates.setdefault(standalone_dir.parent.name, []).append(standalone_dir.parent)

        # Pick one dir per toolkit; several paths usually mean stale copies left by a category move
        result: dict[str, Path] = {}
        for name, dirs in candidates.items():
            if len(dirs) == 1:
                result[name] = dirs[0]
            else:
                # Prefer the one copy that is still a package (has __init__.py); the rest are stale
                with_init = [d for d in dirs if (d / "__init__.py").is_file()]
                if len(with_init) == 1:
                    result[name] = with_init[0]
                    logger.warning(
                        "Tool %r found at multiple paths; using %s. Stale: %s",
                        name,
                        with_init[0],
                        [d for d in dirs if d != with_init[0]],
                    )
                else:
                    # Otherwise take the first path in sorted order so the choice is deterministic
                    ordered = sorted(dirs)
                    result[name] = ordered[0]
                    logger.warning(
                        "Tool %r has multiple valid paths: %s. Using %s.",
                        name,
                        dirs,
                        ordered[0],
                    )

        # Cache the mapping, then remove phantom standalone dirs left behind by moved tools
        cls._tool_dir_cache = result
        cls._cleanup_stale_standalone_dirs(tools_dir)
        return cls._tool_dir_cache

    @classmethod
    def _validate_toolkit(cls, toolkit: str) -> str:
        """Raise ValueError if *toolkit* has no standalone/ directory."""
        if cls._find_tool_dir(toolkit) is not None:
            return toolkit
        raise ValueError(
            f"Invalid toolkit: {toolkit!r}. Available worker groups with standalone dirs: {sorted(cls._get_tool_dirs())}"
        )

    @classmethod
    def _normalize_toolkit(cls, identifier: str) -> str:
        """Accept either a toolkit or a tool_key; return a toolkit.

        Because one toolkit = one persistent subprocess serving all tools
        in that folder, any tool_key inside a folder is operationally
        equivalent to the toolkit itself for worker-management purposes.
        Callers can pass either form; tool_keys are resolved to their
        toolkit via the registry.

        Invariant: this assumes one-worker-per-toolkit. If that ever
        changes (e.g. per-tool_key workers), remove this normalization.

        Args:
            identifier (str): Either a toolkit (folder name) or a tool
                registration key (``@tool(key=...)``).

        Returns:
            str: The toolkit identifier.
        """
        # Lazy import to avoid circular dep: tool_registry imports tool_instance
        from proto_tools.tools.tool_registry import ToolRegistry

        spec = ToolRegistry._registry.get(identifier)
        if spec is not None:
            resolved = spec.source_file.parent.name
            logger.debug("normalized tool_key %r to toolkit %r", identifier, resolved)
            return resolved
        # Already a toolkit - or invalid, in which case _validate_toolkit or
        # _resolve_env_def will surface a clear error downstream.
        return identifier

    @classmethod
    def _shared_envs_root(cls) -> Path:
        """Return the root directory for shared environment definitions.

        Shared envs let multiple tools (e.g. different model families that ship
        in the same Python package) reuse a single micromamba environment on
        disk. A tool opts in by placing ``standalone/shared_env.txt`` containing
        the shared env's directory name. See ``notes/tool-environments.md``.

        Returns:
            Path: Absolute path to ``proto_tools/shared_envs/``.
        """
        return Path(__file__).parent.parent / "shared_envs"

    @classmethod
    def _resolve_backend_name(cls, toolkit: str, backend: str) -> str:
        """Return the backend ``backend`` names for ``toolkit``: itself, or the backend it is an alias of.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): A backend name or alias.

        Returns:
            str: The backend's name.

        Raises:
            ValueError: If ``toolkit`` implements no backend of that name or alias.
        """
        if backend == REFERENCE:
            return REFERENCE
        # Listing the toolkit's backends registers them, and their aliases with them
        valid = cls._toolkit_backends(toolkit)
        if (canonical := canonical_backend(backend)) not in valid:
            raise ValueError(f"{toolkit}: {invalid_backend_reason(backend, valid)}")
        return canonical

    @classmethod
    def _toolkit_device_tables(cls, toolkit: str) -> list[Mapping[str, AbstractSet[str]]]:
        """Return the ``supported_backend_devices`` table of each of ``toolkit``'s tools.

        A toolkit's tools, and the backends they import, register when its package is imported, so a
        toolkit with no registered tool yet is imported first.
        """
        from proto_tools.tools.tool_registry import ToolRegistry

        tool_dir = cls._find_tool_dir(cls._validate_toolkit(toolkit))
        assert tool_dir is not None
        tool_dir = tool_dir.resolve()

        def tables() -> list[Mapping[str, AbstractSet[str]]]:
            return [
                spec.config_model.supported_backend_devices
                for spec in ToolRegistry.list_all()
                if spec.toolkit_dir.resolve() == tool_dir and hasattr(spec.config_model, "supported_backend_devices")
            ]

        found = tables()
        package_root = Path(__file__).resolve().parent.parent.parent
        if not found and tool_dir.is_relative_to(package_root):
            importlib.import_module(".".join(tool_dir.relative_to(package_root).parts))
            found = tables()
        return found

    @classmethod
    def _toolkit_backends(cls, toolkit: str) -> list[str]:
        """Return the backends any of ``toolkit``'s tools implements, ``reference`` first."""
        names = {backend for table in cls._toolkit_device_tables(toolkit) for backend in table}
        return [name for name in backend_names() if name in names | {REFERENCE}]

    @classmethod
    def _device_kinds(cls, toolkit: str, backend: str) -> tuple[str, ...]:
        """Return the accelerator kinds any of ``toolkit``'s tools lists for ``backend``, in ``ACCELERATOR_KINDS`` order.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): Backend name.

        Returns:
            tuple[str, ...]: The kinds, e.g. ``("cuda",)``; empty when the backend runs on cpu only.
        """
        listed = {kind for table in cls._toolkit_device_tables(toolkit) for kind in table.get(backend, ())}
        return tuple(kind for kind in ACCELERATOR_KINDS if kind in listed)

    def _resolve_device(self, device: str) -> str:
        """Resolve a ``gpu`` device among the accelerator kinds this instance's backend runs on.

        A call through a tool's wrapper arrives resolved by ``BaseConfig.resolve_execution``. This
        covers the callers without a config: ``run_in_env``, a direct run, and a device move.

        Args:
            device (str): Device string, e.g. ``"gpu"``, ``"gpu:1"``, ``"mps"`` or ``"cpu"``.

        Returns:
            str: The concrete device; any form other than ``gpu`` passes through.

        Raises:
            ValueError: If the backend runs on no accelerator kind, or none of its kinds is visible.
        """
        if parse_device_string(device).kind != "gpu":
            return device
        kinds = self._device_kinds(self.toolkit, self.backend)
        if not kinds:
            raise ValueError(
                f"{self.toolkit}: backend {self.backend!r} runs on no GPU kind, so device={device!r} cannot "
                "run; set device='cpu'"
            )
        return resolve_device(device, kinds=kinds)

    @classmethod
    def _env_backend(cls, toolkit: str, backend: str) -> str:
        """Return the backend whose folder ``toolkit`` runs ``backend`` from.

        That is ``backend`` itself when the toolkit has a ``standalone_<backend>/`` folder, and
        ``reference`` otherwise, since a backend without a folder runs the reference worker and env.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): Backend name.

        Returns:
            str: ``backend`` or ``reference``.
        """
        if backend == REFERENCE:
            return REFERENCE
        tool_dir = cls._find_tool_dir(toolkit)
        return backend if tool_dir is not None and (tool_dir / standalone_dir_name(backend)).is_dir() else REFERENCE

    @classmethod
    def _qualified_name(cls, toolkit: str, backend: str = REFERENCE) -> str:
        """Return the name of ``toolkit``'s instance for ``backend``.

        It is the toolkit, plus ``__<backend>`` when the backend has its own folder (see
        ``_env_backend``). It is the instance's default cache key, its own env's name, and the stem
        of its override variable. The double underscore cannot collide with an underscore inside a
        toolkit or backend name, since backend names never contain one.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): Backend name.

        Returns:
            str: ``<toolkit>`` or ``<toolkit>__<backend>``.
        """
        env_backend = cls._env_backend(toolkit, backend)
        return toolkit if env_backend == REFERENCE else f"{toolkit}__{env_backend}"

    @classmethod
    def _standalone_override_var(cls, toolkit: str, backend: str = REFERENCE) -> str:
        """Return the variable that overrides ``toolkit``'s folder for ``backend``.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): Backend name.

        Returns:
            str: ``PROTO_<TOOLKIT>_STANDALONE_DIR``, or ``PROTO_<TOOLKIT>__<BACKEND>_STANDALONE_DIR`` for
                a backend with its own folder.
        """
        # toolkit is the underscored folder name here, but sanitize hyphens
        # defensively so the result is always a valid shell variable name.
        return f"PROTO_{cls._qualified_name(toolkit, backend).upper().replace('-', '_')}_STANDALONE_DIR"

    @classmethod
    def _eject_command(cls, toolkit: str, backend: str = REFERENCE) -> str:
        """Return the ``proto-tools eject-standalone`` command that copies ``toolkit``'s folder for ``backend``.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): Backend name.

        Returns:
            str: The command line.
        """
        env_backend = cls._env_backend(toolkit, backend)
        flag = "" if env_backend == REFERENCE else f" --backend {env_backend}"
        return f"proto-tools eject-standalone {toolkit}{flag}"

    @classmethod
    def _standalone_override_dir(cls, toolkit: str, backend: str = REFERENCE) -> Path | None:
        """Return a user override folder from the variable ``_standalone_override_var`` names.

        The variable lets a user replace a backend's packaged env definition
        (``standalone/`` or ``standalone_<backend>/``) with an editable copy (see
        ``proto-tools eject-standalone``), e.g. to patch ``setup.sh`` for a
        specific cluster or project. Returns ``None`` when the variable is unset.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): Backend name.

        Raises:
            ValueError: If the variable is set but the path is not an existing
                directory, or is missing a required env-def file (``setup.sh``,
                ``python_version.txt``). The message names the variable, the
                resolved path, and how to produce a valid directory.
        """
        var = cls._standalone_override_var(toolkit, backend)
        raw = os.environ.get(var)
        if not raw:
            return None
        eject = cls._eject_command(toolkit, backend)
        path = Path(raw).expanduser()
        if not path.is_dir():
            raise ValueError(
                f"{var}={raw!r} is set but no directory exists there. Create one with "
                f"`{eject}` and point {var} at it, or unset {var}."
            )
        missing = [f for f in ("setup.sh", "python_version.txt") if not (path / f).is_file()]
        if missing:
            raise ValueError(
                f"{var} points to {path}, but a standalone override directory must contain "
                f"setup.sh and python_version.txt (missing: {missing}). "
                f"`{eject}` produces a valid starting point."
            )
        # Report implementation files left by older ejects because editing them has no effect.
        stray = [f for f in ("run.py", "inference.py") if (path / f).is_file()]
        if stray:
            logger.warning(
                "%s contains %s, which %s will NOT use: the override replaces the environment "
                "definition (setup.sh, requirements.txt, ...), not the tool implementation. "
                "Edits to those files have no effect; delete them to avoid confusion.",
                path,
                ", ".join(stray),
                var,
            )
        return path.resolve()

    @classmethod
    def _resolve_env_def(cls, toolkit: str, backend: str = REFERENCE) -> tuple[Path, str]:
        """Resolve a backend's environment-definition directory and env name.

        Honors the backend's override variable when set (validated by
        ``_standalone_override_dir``); the override builds under an isolated env
        name, ``<qualified name>__override_<digest>``, so it never clobbers the
        packaged env and per-project overrides do not collide on disk. Otherwise
        delegates to ``_packaged_env_def``.

        Args:
            toolkit (str): The toolkit's directory name.
            backend (str): Backend name.

        Returns:
            tuple[Path, str]: ``(env_def_dir, env_name)``. ``env_path`` is
                ``env_root / f"{env_name}_env"``.
        """
        override = cls._standalone_override_dir(toolkit, backend)
        if override is not None:
            digest = hashlib.sha256(str(override).encode()).hexdigest()[:8]
            return override, f"{cls._qualified_name(toolkit, backend)}__override_{digest}"
        return cls._packaged_env_def(toolkit, backend)

    # The only Python an override may carry: env config, not tool implementation.
    _EJECTABLE_PY = frozenset({"binary_config.py"})

    @classmethod
    def _eject_ignore(cls, _directory: str, names: list[str]) -> set[str]:
        """Select names ``eject_standalone`` must not copy.

        An override replaces the environment definition, never the tool implementation,
        so ejecting ``run.py``/``inference.py`` would hand the user files their edits
        can't affect. Python is implementation by default; ``binary_config.py`` is the
        one exception, being environment config that happens to be Python.

        Args:
            _directory (str): Directory being copied (unused; required by ``copytree``).
            names (list[str]): Entries in that directory.

        Returns:
            set[str]: Entries to skip.
        """
        skipped = {n for n in names if n in cls._HELPER_ARTIFACTS or n == "__pycache__"}
        skipped |= {n for n in names if n.endswith(".py") and n not in cls._EJECTABLE_PY}
        return skipped

    @classmethod
    def eject_standalone(cls, toolkit: str, dest_root: Path, backend: str = REFERENCE) -> Path:
        """Copy a backend's packaged env-def dir to ``dest_root/<qualified name>/``.

        Gives the user an editable, working-directory copy of the files the
        backend's environment is *built* from (``setup.sh``, ``python_version.txt``,
        ``requirements.txt``, ``env_vars.txt``, ``binary_config.py``, ...), as the
        starting point for an override (see ``_standalone_override_var``). Always
        copies the *packaged* definition (resolving shared envs and ``toolkit:``
        references), ignoring any active override.

        The override changes only the environment definition. Exclude tool
        implementation files such as ``run.py``, ``inference.py``, and their
        imports because editing copied versions would have no effect.

        Args:
            toolkit (str): Toolkit or tool identifier.
            dest_root (Path): Directory the copy is placed in.
            backend (str): Backend whose folder to copy.

        Returns:
            Path: The destination directory (``dest_root/<qualified name>``).

        Raises:
            ValueError: If the toolkit is unknown.
            FileExistsError: If the destination already exists.
        """
        toolkit = cls._validate_toolkit(cls._normalize_toolkit(toolkit))
        backend = cls._resolve_backend_name(cls._normalize_toolkit(toolkit), backend)
        src, _ = cls._packaged_env_def(toolkit, backend, follow_overrides=False)
        dest = (Path(dest_root) / cls._qualified_name(toolkit, backend)).resolve()
        if dest.exists():
            raise FileExistsError(f"{dest} already exists; remove it or pass a different --dir.")
        shutil.copytree(src, dest, ignore=cls._eject_ignore)
        # A shared env def holds no platforms.yaml; keep the backend folder's own so the override stays verified
        tool_dir = cls._find_tool_dir(toolkit)
        folder = standalone_dir_name(cls._env_backend(toolkit, backend))
        platforms = None if tool_dir is None else tool_dir / folder / PLATFORMS_FILE
        if platforms is not None and platforms.is_file() and not (dest / PLATFORMS_FILE).exists():
            shutil.copy2(platforms, dest / PLATFORMS_FILE)
        return dest

    @classmethod
    def _packaged_env_def(
        cls, toolkit: str, backend: str = REFERENCE, *, follow_overrides: bool = True
    ) -> tuple[Path, str]:
        """Resolve the environment-definition directory and env name a toolkit ships with for a backend.

        The backend's folder is ``standalone/`` for ``reference`` and
        ``standalone_<backend>/`` for a backend that has one; any other backend
        uses ``standalone/`` (see ``_env_backend``). If the folder contains
        ``shared_env.txt``, the env def comes from ``shared_envs/<name>/`` and the
        env name is ``<name>``, whichever folder names it; multiple folders opting
        into the same shared env share one physical env on disk (see
        ``_shared_env_def`` for an out-of-tree toolkit's shared envs and
        ``toolkit:`` references). Otherwise the env def is the folder itself and
        the env name is the qualified name (see ``_qualified_name``), with an
        ``__ext_{digest}`` suffix for an out-of-tree toolkit (see
        ``_external_package``). The backend's override variable is never
        consulted here.

        Args:
            toolkit (str): The tool's directory name (e.g. ``"esm3"``).
            backend (str): Backend name.
            follow_overrides (bool): Whether a ``toolkit:<name>`` reference resolves to the env
                ``<name>`` runs in, honoring its override, rather than the env ``<name>`` ships with.

        Returns:
            tuple[Path, str]: ``(env_def_dir, env_name)``. ``env_def_dir``
                contains ``setup.sh`` (and optionally ``requirements.txt``,
                ``python_version.txt``, ``env_vars.txt``). ``env_name`` is used
                to compute ``env_path = env_root / f"{env_name}_env"``.

        Raises:
            ValueError: If the tool dir is unknown, ``shared_env.txt`` is empty or
                names a shared env or toolkit that cannot be used (see
                ``_shared_env_def``), the tool dir contains both ``shared_env.txt``
                and an env-def file (ambiguous), or no ``setup.sh`` is found.
        """
        tool_dir = cls._find_tool_dir(toolkit)
        if tool_dir is None:
            raise ValueError(f"Unknown tool {toolkit!r}; valid: {sorted(cls._get_tool_dirs())}")

        standalone_dir = tool_dir / standalone_dir_name(cls._env_backend(toolkit, backend))
        marker = standalone_dir / "shared_env.txt"
        local_setup = standalone_dir / "setup.sh"

        if marker.is_file():
            # Catch any stray env-def file alongside the marker - silently
            # falling back to the shared dir would mask migration mistakes.
            stray_env_def_files = [
                name
                for name in ("setup.sh", "requirements.txt", "python_version.txt", "uv_version.txt", "env_vars.txt")
                if (standalone_dir / name).is_file()
            ]
            if stray_env_def_files:
                raise ValueError(
                    f"Tool {toolkit!r} has shared_env.txt alongside stray env-def file(s) "
                    f"{stray_env_def_files} in {standalone_dir}; delete the local file(s) "
                    "to use the shared env, or delete shared_env.txt to use a private env."
                )
            shared_name = marker.read_text().strip()
            if not shared_name:
                raise ValueError(f"shared_env.txt for tool {toolkit!r} is empty")
            return cls._shared_env_def(toolkit, tool_dir, shared_name, follow_overrides=follow_overrides)

        if not local_setup.is_file():
            raise ValueError(f"No setup.sh found for tool {toolkit!r} (looked in {standalone_dir})")
        name = cls._qualified_name(toolkit, backend)
        package = cls._external_package(toolkit, tool_dir)
        return standalone_dir, name if package is None else f"{name}{cls._external_suffix(package)}"

    @classmethod
    def _shared_env_def(
        cls, toolkit: str, tool_dir: Path, shared_name: str, *, follow_overrides: bool = True
    ) -> tuple[Path, str]:
        """Resolve the shared env a toolkit's ``shared_env.txt`` names.

        A packaged toolkit's name resolves to ``proto_tools/shared_envs/<name>/``. An out-of-tree
        toolkit at ``{package}/tools/{category}/{toolkit}`` first looks in ``{package}/shared_envs/``
        (as ``proto_tools/shared_envs/`` sits next to ``proto_tools/tools/``). Such an env is named
        ``{shared_name}__ext_{digest}``, the digest being of that package, so every toolkit in the
        package shares it. A name not found there resolves to ``proto_tools/shared_envs/`` unchanged.

        An out-of-tree toolkit may instead name a packaged toolkit as ``toolkit:<name>`` and run in
        that toolkit's env. Packaged toolkits share only through ``proto_tools/shared_envs/``, so every
        shared packaged env is listed there.

        Args:
            toolkit (str): The referencing toolkit's directory name.
            tool_dir (Path): The referencing toolkit's directory.
            shared_name (str): The contents of its ``shared_env.txt``.
            follow_overrides (bool): Whether a ``toolkit:<name>`` reference honors ``<name>``'s
                ``PROTO_<NAME>_STANDALONE_DIR`` override.

        Returns:
            tuple[Path, str]: ``(env_def_dir, env_name)``, as for ``_packaged_env_def``.

        Raises:
            ValueError: If the shared env does not exist or has no ``setup.sh``, its name exists both
                in the toolkit's package and in proto_tools, or a ``toolkit:`` reference comes from a
                packaged toolkit or names a toolkit proto-tools does not ship.
        """
        package = cls._external_package(toolkit, tool_dir)
        if shared_name.startswith("toolkit:"):
            target = shared_name.removeprefix("toolkit:")
            if package is None:
                raise ValueError(
                    f"Tool {toolkit!r} references {shared_name!r}, but only out-of-tree toolkits can run in "
                    "another toolkit's env; move the env to proto_tools/shared_envs/ and reference it by name."
                )
            if target not in cls._get_tool_dirs():
                raise ValueError(
                    f"Tool {toolkit!r} references the env of unknown proto-tools toolkit {target!r}; "
                    f"valid: {sorted(cls._get_tool_dirs())}"
                )
            return cls._resolve_env_def(target) if follow_overrides else cls._packaged_env_def(target)

        packaged = cls._shared_envs_root() / shared_name
        if package is None:
            cls._require_shared_setup(toolkit, shared_name, packaged)
            return packaged, shared_name

        # A package's shared_envs/ is found only for the {package}/tools/{category}/{toolkit} layout.
        in_layout = tool_dir.parents[1].name == "tools"
        package_dir = tool_dir.parents[2]
        external = package_dir / "shared_envs" / shared_name
        if not (in_layout and external.is_dir()):
            if not packaged.is_dir():
                searched = (
                    f"its package ({external}) or proto-tools ({packaged})"
                    if in_layout
                    else f"proto-tools ({packaged}); a package's shared_envs/ is searched only for a toolkit "
                    f"at <package>/tools/<category>/<toolkit>, and {tool_dir} is not"
                )
                raise ValueError(
                    f"Tool {toolkit!r} references shared env {shared_name!r}, which is not defined in {searched}."
                )
            cls._require_shared_setup(toolkit, shared_name, packaged)
            return packaged, shared_name
        if packaged.is_dir():
            raise ValueError(
                f"Shared env {shared_name!r} is defined both in {external} and in {packaged}; "
                "rename the directory under your package's shared_envs/ (and the shared_env.txt files naming it)."
            )
        cls._require_shared_setup(toolkit, shared_name, external)
        # The package owning shared_envs/ is the toolkit package minus its tools.{category}.{toolkit} tail.
        owner = ".".join(package.split(".")[:-3]) if isinstance(package, str) else ""
        return external, f"{shared_name}{cls._external_suffix(owner or package_dir.resolve())}"

    @staticmethod
    def _require_shared_setup(toolkit: str, shared_name: str, env_def_dir: Path) -> None:
        """Raise unless a shared env definition directory contains ``setup.sh``."""
        shared_setup = env_def_dir / "setup.sh"
        if not shared_setup.is_file():
            raise ValueError(
                f"Tool {toolkit!r} references shared env {shared_name!r}, but {shared_setup} does not exist."
            )

    @classmethod
    def _external_package(cls, toolkit: str, tool_dir: Path) -> str | Path | None:
        """Return the package defining an out-of-tree toolkit, or None for a packaged one.

        The package (e.g. ``mypkg.tools.scoring.mytool``) is what namespaces the toolkit's env names
        under ``proto_tool_envs/``: every install of one downstream package shares its envs, and
        two packages with a same-named toolkit never build over each other's.

        Args:
            toolkit (str): The toolkit's directory name.
            tool_dir (Path): The toolkit directory.

        Returns:
            str | Path | None: The toolkit's dotted package, or its resolved directory for a module
                loaded without a package. None if ``tool_dir`` is not a registered out-of-tree toolkit.
        """
        if toolkit in cls._get_tool_dirs():
            return None
        spec = cls._external_toolkit_spec(toolkit)
        if spec is None or spec.toolkit_dir != tool_dir:
            return None
        # The defining module's package is the toolkit package, for a sibling module and for __init__.py alike.
        module = sys.modules.get(spec.function.__module__)
        return getattr(module, "__package__", None) or tool_dir.resolve()

    @staticmethod
    def _external_suffix(owner: str | Path) -> str:
        """Return the ``__ext_{digest}`` env-name suffix for an out-of-tree owner.

        Args:
            owner (str | Path): The owning package's dotted name, or its directory when it has none.

        Returns:
            str: ``__ext_`` followed by the first 8 hex digits of the owner's SHA-256.
        """
        return f"__ext_{hashlib.sha256(str(owner).encode()).hexdigest()[:8]}"

    @classmethod
    def _find_script(cls, toolkit: str, backend: str = REFERENCE) -> Path:
        """Find a backend's worker script (inference.py or run.py) in its folder (see ``_env_backend``)."""
        tool_dir = cls._find_tool_dir(toolkit)
        if tool_dir is not None:
            standalone_dir = tool_dir / standalone_dir_name(cls._env_backend(toolkit, backend))
            # Prefer inference.py, then run.py
            for name in ("inference.py", "run.py"):
                candidate = standalone_dir / name
                if candidate.is_file():
                    return candidate
            # Fall back to first .py file that isn't __init__.py or config
            for py_file in sorted(standalone_dir.glob("*.py")):
                if py_file.name not in ("__init__.py", "binary_config.py"):
                    return py_file
        raise ValueError(f"No standalone script found for tool {toolkit!r}")

    def _setup_hash(self) -> str:
        """Short SHA-256 of every setup input beside ``setup.sh``, and the resolved version files, for change detection.

        Every file in the folder counts, by name and content, so one ``setup.sh`` reads on its own (a
        pinned release, say) rebuilds the env when it changes. Left out are the files setup never
        installs: Python sources, which the worker runs from the checkout, ``platforms.yaml``,
        dotfiles and subfolders.
        """
        h = hashlib.sha256()
        folder = self.setup_script.parent
        for path in sorted(folder.iterdir()):
            if (
                path.is_file()
                and path.suffix != ".py"
                and path.name != PLATFORMS_FILE
                and not path.name.startswith(".")
            ):
                h.update(path.name.encode())
                h.update(path.read_bytes())
        # The resolved versions too: a keyed file resolves differently across platforms (PROTO_HOME may be shared).
        if (folder / "python_version.txt").exists():
            h.update(self._get_python_version().encode())
        # Only a tool-specific override rebuilds its env; bumping UV_VERSION does not, since uv
        # runs only while an env is built and a finished env does not depend on it.
        if (folder / "uv_version.txt").exists():
            h.update(self._get_uv_version().encode())
        return h.hexdigest()[:16]

    @staticmethod
    def _stderr_tail(stderr: str | None) -> str:
        """Return all non-empty lines of stderr for error messages."""
        if not stderr:
            return ""
        lines = [line for line in stderr.strip().splitlines() if line.strip()]
        return "\n".join(lines)

    @classmethod
    def _called_process_detail(cls, exc: subprocess.CalledProcessError) -> str:
        """Decode captured stderr (falling back to stdout) from a failed run.

        ``capture_output=True`` leaves the bytes on the exception but the
        default ``CalledProcessError`` message drops them, so callers must pull
        them out to surface anything useful.
        """

        def _decode(stream: object) -> str:
            if isinstance(stream, bytes):
                return stream.decode("utf-8", errors="replace")
            return stream if isinstance(stream, str) else ""

        # Tail each stream before falling back, so a blank-only stderr (which
        # tails to "") still yields stdout instead of short-circuiting on it.
        return cls._stderr_tail(_decode(exc.stderr)) or cls._stderr_tail(_decode(exc.stdout))

    @staticmethod
    def _parse_asset_sentinel(output: str | None) -> tuple[str, str] | None:
        """Detect the asset-not-provisioned sentinel in output.

        A tool's ``setup.sh`` prints
        ``[proto-tools] ASSET_NOT_AVAILABLE: <toolkit>:<asset_kind>`` to
        stderr and exits 64. Returns ``(toolkit, asset_kind)`` when
        present (any line — checks the whole output, not just the tail, so it
        survives even if subsequent shell teardown adds noise after exit).

        Args:
            output (str | None): Combined stdout/stderr from the failed
                subprocess.

        Returns:
            tuple[str, str] | None: ``(toolkit, asset_kind)`` if the sentinel
                is present, else ``None``.
        """
        if not output:
            return None
        prefix = "[proto-tools] ASSET_NOT_AVAILABLE: "
        for line in output.splitlines():
            stripped = line.strip()
            if stripped.startswith(prefix):
                payload = stripped[len(prefix) :].strip()
                if ":" in payload:
                    toolkit, asset_kind = payload.split(":", 1)
                    return toolkit.strip(), asset_kind.strip()
        return None

    # Object-store and transfer errors that indicate an incomplete clone rather
    # than a bad package. Paired with the wrapper text uv adds so a tool that runs
    # git itself does not get pointed at uv's cache.
    _GIT_CACHE_CORRUPTION_SIGNATURES: ClassVar[tuple[str, ...]] = (
        "unable to read tree",
        "unpack-objects failed",
        "fetch-pack: unexpected disconnect",
        "did not send all necessary objects",
        "failed to fetch commit",
        "early EOF",
    )

    @staticmethod
    def _git_cache_hint(output: str | None) -> str:
        """Guidance for a build that failed against a corrupt clone in uv's git cache.

        An interrupted fetch can leave a partially populated object store in
        ``uv_cache/git-v0``. uv reuses that entry on later builds without
        revalidating it, so a one-off network fault becomes a failure that
        repeats every time, reported as ``unable to read tree`` — which points
        at the package rather than at the cache.

        Returns an empty string unless the output carries both a git
        object-store error and the git wrapper text uv adds.
        """
        if not output or not any(sig in output for sig in ToolInstance._GIT_CACHE_CORRUPTION_SIGNATURES):
            return ""
        if "Git operation failed" not in output and "git-v0" not in output:
            return ""

        from proto_tools.utils.proto_home import get_proto_home

        cache_dir = os.environ.get("UV_CACHE_DIR") or str(get_proto_home() / "uv_cache")
        return (
            "\n\nThis looks like a corrupt clone in uv's git cache rather than a broken package. "
            "An interrupted fetch leaves an incomplete object store that uv reuses without "
            "revalidating, so the build keeps failing until the cache entry is removed:\n"
            f"  rm -rf {cache_dir}/git-v0\n"
            "  # then re-run; uv re-clones from scratch."
        )

    def _fix_env_hint(self) -> str:
        """Guidance appended to env-build failures, pointing at the ``fix-env`` skill."""
        var = self._standalone_override_var(self.toolkit, self.backend)
        return (
            f"\n\nThis is an environment-build failure: {self.qualified_name}'s standalone setup "
            "(setup.sh, etc.) is fully editable to match any hardware/software. "
            "Use the proto-tools `fix-env` skill — eject, patch, and iterate until it builds:\n"
            f"  {self._eject_command(self.toolkit, self.backend)}\n"
            f'  export {var}="$PWD/proto_standalone/{self.qualified_name}"\n'
            "  # re-run with PROTO_ENV_VERBOSE=1, edit setup.sh, re-run."
        )

    def _failure_summary(self) -> str:
        """Return the last line of setup output in a FAILED STATUS.txt, which usually names the error."""
        status_file = self.env_path / "STATUS.txt"
        if not status_file.exists():
            return ""
        output = status_file.read_text().partition("\nOUTPUT:\n")[2]
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        return lines[-1][:200] if lines else ""

    def _built_without_gpu_now_visible(self, status: str) -> bool:
        """Whether the env was built where no GPU was visible, and one is visible now.

        ``setup.sh`` installs CPU-only PyTorch and JAX when it sees no GPU (a login node, or a run with
        ``CUDA_VISIBLE_DEVICES=``), so such an env must be built again before it can use one. Only that
        direction: a GPU build runs on CPU too, so a CPU-only machine sharing the env keeps it. An env
        built before the platform was recorded counts as a CPU build when it holds a ``+cpu`` torch.

        Args:
            status (str): The env's STATUS.txt.

        Returns:
            bool: True when the env should be built again for the GPU.
        """
        from proto_tools.utils.compute_deps import detect_compute_environment

        if detect_compute_environment()["DETECTED_COMPUTE_PLATFORM"] != "cuda":
            return False
        recorded = _status_field(status, "Compute platform")
        if recorded is not None:
            stale = recorded == "cpu"
        else:
            # Built before the platform was recorded: a CPU-only torch on disk says it was a CPU build.
            stale = any(self.env_path.glob("lib/python*/site-packages/torch-*+cpu.dist-info"))
        return stale

    def _driver_too_old_reason(self, status: str) -> str | None:
        """Return why the env cannot run on this machine's driver, or None when it can.

        Stale only when this driver is older than the build driver and too old for one of the env's
        CUDA builds (older than the oldest driver ``compute_deps`` hands that build to). Keeps the env
        when it cannot tell: an unreadable driver, no GPU, or no recorded build.

        Args:
            status (str): The env's STATUS.txt.

        Returns:
            str | None: The reason, or None when the env runs here.
        """
        from proto_tools.utils import compute_deps

        now = compute_deps.detect_compute_environment()
        built_on = _status_field(status, "Driver")
        if now["DETECTED_COMPUTE_PLATFORM"] != "cuda" or built_on is None:
            return None
        driver = int(now["DETECTED_DRIVER_VERSION"])
        if driver == 0 or driver >= int(built_on):
            return None
        for build in (_status_field(status, "Torch CUDA build"), _status_field(status, "JAX CUDA build")):
            needs = compute_deps.min_driver_for(build) if build else None
            if needs is not None and driver < needs:
                return f"it was built for {build}, which needs NVIDIA driver {needs}+, and this machine has driver {driver}"
        return None

    def _is_env_ok(self) -> bool:
        """Check STATUS.txt, the Python executable, the setup hash, the compute build, and the weights."""
        status_file = self.env_path / "STATUS.txt"
        if not status_file.exists():
            return False
        try:
            status = status_file.read_text()
            if not status.startswith("SUCCESS"):
                return False
            python_exe = self.env_path / "bin" / "python"
            if not python_exe.exists():
                return False
            result = subprocess.run(
                [str(python_exe), "--version"],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if result.returncode != 0:
                return False
            # Compare stored hash to current setup files
            if _status_field(status, "Setup hash") != self._setup_hash():
                return False
            if self._built_without_gpu_now_visible(status) or self._driver_too_old_reason(status):
                return False
            # Weights setup.sh downloaded may have been deleted since (e.g. a scratch purge)
            return weights_problem(self.env_path) is None
        except Exception:
            return False

    @staticmethod
    def _clean_package_archives(mamba_bin: Path) -> None:
        """Remove downloaded package archives from the micromamba cache.

        An archive is spent once extracted: ``micromamba`` hardlinks a new env
        from the extracted package directories under ``pkgs/``, never from the
        ``.conda`` / ``.tar.bz2`` files, so dropping them reclaims disk without
        making later env creation re-download or re-extract anything. Extracted
        packages are left alone (that is ``clean --packages``, which would).

        Called only after a successful build, so a failed build keeps its
        downloads for the retry. Best-effort: cleanup never fails a build that
        already succeeded.
        """
        try:
            subprocess.run(
                [str(mamba_bin), "clean", "--tarballs", "--yes"],
                env={**os.environ, "MAMBA_ROOT_PREFIX": str(ToolInstance._get_micromamba_root())},
                check=False,
                capture_output=True,
                timeout=300,
            )
        except (subprocess.SubprocessError, OSError) as e:
            logger.debug("Could not clean micromamba package archives: %s", e)

    def _schedule_uv_prune(self, cache_dir: Path) -> None:
        """Start a background prune of the uv cache this build used (see :mod:`proto_tools.utils.uv_prune`).

        Skipped for an env pinned to another uv, which could misjudge the default uv's cache entries.
        Best-effort, like :meth:`_clean_package_archives`: it never fails a build that succeeded.
        """
        # Imported here: the detached prune runs this module with -m, which a package-level import would shadow
        from proto_tools.utils import uv_prune

        uv = self.env_path / "bin" / "uv"
        if self._get_uv_version() != UV_VERSION or not uv.is_file():
            return
        try:
            uv_prune.schedule(uv, cache_dir)
        except OSError as e:
            logger.debug("Could not start a uv cache prune: %s", e)

    def _create_env(self) -> None:
        """Create (or rebuild) the tool's isolated environment.

        A previously working env (STATUS ``SUCCESS``) is moved aside while the new one builds and is
        restored if the build fails, so a failed rebuild never destroys the last working env. The restored
        env's STATUS.txt records the failure (see :meth:`_record_failed_rebuild`). Any other existing env is
        removed.
        """
        previous = self.env_path.with_name(f"{self.env_path.name}.previous")
        if self.env_path.exists() and not self._is_env_ok():
            status_file = self.env_path / "STATUS.txt"
            status = status_file.read_text() if status_file.exists() else ""
            if status.startswith("SUCCESS"):
                if self._built_without_gpu_now_visible(status):
                    logger.info(
                        "Rebuilding %s for the GPU: it was built where no GPU was visible, so it has CPU-only packages",
                        self.toolkit,
                    )
                elif reason := self._driver_too_old_reason(status):
                    logger.warning("Rebuilding %s: %s", self.toolkit, reason)
                logger.info("Moving environment at %s aside to %s while it rebuilds", self.env_path, previous)
                shutil.rmtree(previous, ignore_errors=True)
                self.env_path.rename(previous)
            else:
                logger.info("Removing environment at %s", self.env_path)
                shutil.rmtree(self.env_path)
        try:
            self._build_env()
        except BaseException as exc:
            if previous.exists():
                # Interrupts and transient OS errors say nothing about the setup files, so they are not recorded
                if isinstance(exc, Exception) and not _is_transient_os_error(exc):
                    with suppress(OSError):
                        self._record_failed_rebuild(previous, exc)
                logger.warning("Rebuild of %s failed; restoring the previous environment", self.toolkit)
                try:
                    shutil.rmtree(self.env_path, ignore_errors=True)
                    previous.rename(self.env_path)
                except OSError:
                    # The build's error is the one to raise; the next rebuild restores or replaces the kept env
                    logger.error(
                        "Could not restore the previous %s environment, which stays at %s",
                        self.toolkit,
                        previous,
                        exc_info=True,
                    )
            raise
        shutil.rmtree(previous, ignore_errors=True)

    def _record_failed_rebuild(self, previous: Path, exc: Exception) -> None:
        """Record a failed rebuild in the working env at ``previous`` before it is restored.

        The failed build's ``setup.log`` is kept as ``failed_setup.log``, and ``Last failed`` lines replace any
        earlier ones in STATUS.txt. A later successful rebuild writes a fresh env, which drops both.

        Args:
            previous (Path): The working env, moved aside while the rebuild ran.
            exc (Exception): What the rebuild raised.
        """
        restored_log = self.env_path / "failed_setup.log"
        (previous / restored_log.name).unlink(missing_ok=True)
        log_line: list[str] = []
        with suppress(OSError):
            shutil.copy2(self.env_path / "setup.log", previous / restored_log.name)
            log_line = [f"Last failed log: {restored_log}"]
        # The last line of the build's output usually names the error
        detail = self._build_failures.get(self.qualified_name) or str(exc)
        error = next((line.strip() for line in reversed(detail.splitlines()) if line.strip()), type(exc).__name__)
        status_file = previous / "STATUS.txt"
        kept = [line for line in status_file.read_text().splitlines() if not line.startswith("Last failed ")]
        # Swapped in whole, so an interrupted write never leaves the working env without its SUCCESS line
        staged = status_file.with_name(f"{status_file.name}.tmp")
        staged.write_text(
            "\n".join(
                [
                    *kept,
                    f"Last failed rebuild: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
                    f"Last failed setup hash: {self._setup_hash()}",
                    f"Last failed error: {error[:200]}",
                    *log_line,
                ]
            )
            + "\n"
        )
        os.replace(staged, status_file)

    def _build_env(self) -> None:
        """Build the tool's environment at ``env_path``.

        Creates a fresh env via ``micromamba create``, runs ``standalone/setup.sh`` with the tool
        env on PATH, and writes STATUS.txt to record success or failure.
        """
        status_file = self.env_path / "STATUS.txt"
        if (platforms_dir := toolkit_platforms_dir(self.toolkit, self.backend)) and (note := build_note(platforms_dir)):
            logger.warning("Building %s's environment: %s", self.toolkit, note)

        # Ensure micromamba is available
        mamba_bin = self._ensure_micromamba()

        # Get Python version for this tool
        python_version = self._get_python_version()

        # Create fresh micromamba environment
        set_substatus(f"Setting up environment for {self.toolkit}")
        # Set MAMBA_ROOT_PREFIX to the .micromamba dir (same filesystem as
        # tool_envs/) so the package cache lives alongside the envs and
        # micromamba can hardlink instead of copying (on macOS it always copies).
        mamba_env = {**os.environ, "MAMBA_ROOT_PREFIX": str(self._get_micromamba_root())}
        try:
            subprocess.run(
                [
                    str(mamba_bin),
                    "create",
                    "-y",
                    "-p",
                    str(self.env_path),
                    f"python={python_version}",
                    "pip",
                    f"uv={self._get_uv_version()}",
                    "-c",
                    "conda-forge",
                ],
                check=True,
                capture_output=True,
                env=mamba_env,
            )
        except subprocess.CalledProcessError as e:
            detail = self._called_process_detail(e)
            logger.error(
                "micromamba create failed for %s (exit %s):\n%s",
                self.toolkit,
                e.returncode,
                detail,
            )
            self._build_failures[self.qualified_name] = detail
            raise RuntimeError(
                f"{self.toolkit}: micromamba create failed (exit {e.returncode}): "
                f"{detail or '<no output>'}{self._fix_env_hint()}"
            ) from e

        # Run setup.sh directly (not via micromamba run, which overwrites PATH
        # and strips conda prefix - breaking access to git, curl, gcc, etc.)
        try:
            subprocess.run(["chmod", "+x", str(self.setup_script)], check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            detail = self._called_process_detail(e)
            self._build_failures[self.qualified_name] = detail
            raise RuntimeError(
                f"{self.toolkit}: failed to chmod +x {self.setup_script} (exit {e.returncode}): "
                f"{detail or '<no output>'}{self._fix_env_hint()}"
            ) from e

        # Ensure foundation environment (provides git, curl, gcc, g++).
        # Returns None when the host already provides these - see
        # foundation_env.host_has_foundation_tools for the contract.
        foundation_path = self._ensure_foundation_env()

        # [no_passthrough] guards the worker's libraries at runtime. Setup builds with host tools such as
        # git, whose libraries may come only from the parent's LD_LIBRARY_PATH (a cluster's module-loaded
        # git), so it runs with the same environment every other toolkit's setup already gets
        env = _build_subprocess_env(
            self.device,
            tool_env_path=self.env_path,
            tool_env_vars={**self._tool_env_vars, "no_passthrough": []},
            toolkit=self.toolkit,
        )

        # Prepend foundation env bin/ so setup scripts always have access to
        # git, curl, gcc. Priority: tool_env/bin > foundation_env/bin > rest.
        # Skipped when foundation_path is None (host satisfies the contract).
        if foundation_path is not None:
            foundation_bin = str(foundation_path / "bin")
            path_parts = env["PATH"].split(":")
            if foundation_bin not in path_parts:
                tool_bin = str(self.env_path / "bin")
                if tool_bin in path_parts:
                    idx = path_parts.index(tool_bin) + 1
                    path_parts.insert(idx, foundation_bin)
                else:
                    path_parts.insert(0, foundation_bin)
                env["PATH"] = ":".join(path_parts)
            env["FOUNDATION_ENV_PATH"] = str(foundation_path.absolute())

        env["VENV_PATH"] = str(self.env_path.absolute())
        env["PYTHON_EXE"] = str(self.env_path.absolute() / "bin" / "python")
        env["PIP_EXE"] = str(self.env_path.absolute() / "bin" / "pip")
        env["MAMBA_BIN"] = str(mamba_bin.absolute())
        # setup.sh's own micromamba calls share proto's package cache beside the envs, so they hardlink
        # and get the archive cleanup, instead of falling back to the user's default root
        env["MAMBA_ROOT_PREFIX"] = str(self._get_micromamba_root())
        env["PROTO_INSTALL_BINARY"] = str(Path(__file__).parent.absolute() / "install_binary.py")
        # proto_resolve_weights_dir appends each weights folder setup.sh fills here
        record = self.env_path / RECORD_NAME
        record.unlink(missing_ok=True)
        env[RECORD_ENV_VAR] = str(record.absolute())
        # Install under the caps on releases known to break this machine
        env_caps = write_env_caps(self.env_path, env)
        if env_caps is not None:
            env["UV_CONSTRAINT"] = env["PIP_CONSTRAINT"] = str(env_caps)

        returncode, combined_output = _run_setup_script(
            self.setup_script,
            cwd=self.setup_script.parent,
            env=env,
            log_path=self.env_path / "setup.log",
            toolkit=self.qualified_name,
        )

        if returncode == 0:
            write_manifest(self.env_path, self.toolkit)
            status_file.write_text(
                f"SUCCESS\nSetup hash: {self._setup_hash()}\n{_build_status_lines(env, self.env_path)}"
            )
            logger.debug("Environment setup completed for %s", self.toolkit)
            self._clean_package_archives(mamba_bin)
            self._schedule_uv_prune(Path(env["UV_CACHE_DIR"]))
        else:
            tail = self._stderr_tail(combined_output)
            logger.error(
                "Environment setup failed for %s (exit %d):\n%s",
                self.toolkit,
                returncode,
                tail,
            )
            if combined_output:
                logger.debug("Full setup output for %s:\n%s", self.toolkit, combined_output)
            status_file.write_text(
                f"FAILED\n\n"
                f"Return code: {returncode}\n"
                f"Command: {self.setup_script}\n"
                f"Setup hash: {self._setup_hash()}\n"
                f"Timestamp: {datetime.datetime.now()}\n\n"
                f"OUTPUT:\n{combined_output or ''}\n"
            )
            self._build_failures[self.qualified_name] = tail

            # Asset-not-provisioned signalled by the setup.sh sentinel:
            # raise the typed exception so the test layer converts it to a skip
            # instead of a hard failure.
            sentinel = self._parse_asset_sentinel(combined_output)
            if sentinel is not None:
                toolkit, asset_kind = sentinel
                raise MissingAssetError(toolkit, asset_kind, tail)

            raise RuntimeError(
                f"{self.toolkit}: setup.sh failed (exit {returncode}): {tail or '<no stderr>'}"
                f"{self._git_cache_hint(combined_output)}{self._fix_env_hint()}"
            )


atexit.register(ToolInstance.clear_all)
