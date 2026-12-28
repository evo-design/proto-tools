"""Keep a tool subprocess alive between calls so its model can be reused.

The parent and worker exchange JSON-line messages over stdin and stdout.
"""

import collections
import contextlib
import functools
import json
import logging
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import IO, Any

from proto_tools.utils.download_progress import DownloadWatch, ProgressDeadline
from proto_tools.utils.weights_layout import (
    COMPILE_CACHE_VARS,
    GENERAL_COMPILE_CACHE_VARS,
    compile_cache_env,
    toolkit_cache_env,
    weights_key,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Helper Functions
# ============================================================================

# Default per-worker bounded stderr buffer size, used by _crash_context. Override via PROTO_WORKER_STDERR_BUFFER_LINES.
_DEFAULT_STDERR_BUFFER_LINES = 20

# Read response framing: chunk size per os.read, and the post-header window to drain the body.
_READ_CHUNK = 65536
_BODY_GRACE_SECONDS = 30

# Heartbeat: while a single worker request is in flight longer than this, log a WARNING so a
# hung inference / model load is visible live (prod surfaces only proto_tools WARNING+). 0 disables.
# Override via PROTO_WORKER_HEARTBEAT_SECONDS. Set well above healthy first loads, which can spend
# minutes downloading weights or JIT-compiling kernels (Evo 2 Flash takes ~10 min on a fresh cache).
_DEFAULT_HEARTBEAT_SECONDS = 900.0


def _verbose_to_log_level(verbose: int) -> int:
    """Map the 0-3 ``verbose`` scale to a stdlib logging level for console handlers.

    | verbose | log level |
    | 0       | WARNING   |
    | 1       | INFO      |
    | 2       | DEBUG     |
    | 3       | DEBUG     | (raw subprocess stderr also teed)
    """
    if verbose <= 0:
        return logging.WARNING
    if verbose == 1:
        return logging.INFO
    return logging.DEBUG


def _apply_verbose_to_console_handlers(verbose: int) -> None:
    """Set every console ``StreamHandler`` reachable from ``proto_tools`` to the verbose-mapped level.

    Change console handlers without filtering the originating logger, so file
    handlers and :class:`SpinnerFromLogsHandler` still receive every level.
    Check both ``proto_tools`` and ``root`` because ``setup_logging`` attaches
    its console handler to the root logger.
    """
    target_level = _verbose_to_log_level(verbose)
    for logger_name in ("proto_tools", ""):
        for h in logging.getLogger(logger_name).handlers:
            if type(h) is logging.StreamHandler:
                h.setLevel(target_level)


def _stderr_buffer_lines() -> int:
    """Read ``PROTO_WORKER_STDERR_BUFFER_LINES`` as a positive int, else default."""
    raw = os.environ.get("PROTO_WORKER_STDERR_BUFFER_LINES")
    if raw is None:
        return _DEFAULT_STDERR_BUFFER_LINES
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_STDERR_BUFFER_LINES
    return max(1, n)


def _heartbeat_interval_seconds() -> float:
    """Read ``PROTO_WORKER_HEARTBEAT_SECONDS`` as a float, else default. <=0 disables heartbeats."""
    raw = os.environ.get("PROTO_WORKER_HEARTBEAT_SECONDS")
    if raw is None:
        return _DEFAULT_HEARTBEAT_SECONDS
    try:
        return float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_HEARTBEAT_SECONDS


# ============================================================================
# Subprocess stderr demultiplexing (shared by PersistentWorker and one-shot)
# ============================================================================
# Tagged lines (``\x00LOG\x00<json>``) are demuxed by `_reemit_tagged_line`; untagged lines hit `_handle_raw_stderr_line` (ring buffer + optional raw_tee at verbose level 3). See notes/logging.md for the full architecture.


def _handle_raw_stderr_line(line: str, buffer: "collections.deque[str]", raw_tee: bool) -> None:
    r"""Handle one untagged stderr line: ring buffer + optional tee to parent stderr.

    Progress-bar lines (tqdm-style ``\r<frame1>\r...<final>\n``) keep only the
    last ``\r``-separated segment so the final completion state survives.

    Args:
        line (str): The raw line read from the subprocess's stderr.
        buffer (collections.deque[str]): Bounded ring buffer to append to.
        raw_tee (bool): If True, mirror the line to the parent's ``sys.stderr``.
    """
    if "\r" in line:
        line = line.rsplit("\r", 1)[-1]
    text = line.rstrip()
    if not text:
        return
    buffer.append(text)
    if raw_tee:
        sys.stderr.write(line)
        sys.stderr.flush()


def _reemit_tagged_line(
    parent_logger: logging.Logger,
    line: str,
    buffer: "collections.deque[str]",
) -> None:
    r"""Parse one ``\x00LOG\x00<json>\n`` line and re-emit it on the parent logger.

    If JSON parsing fails, pass the line to :func:`_handle_raw_stderr_line`
    as untagged output with ``raw_tee=False``. It may be ordinary output
    that happens to start with the sentinel. Retain it in the diagnostic
    buffer without displaying it, including at verbosity level 2.

    Args:
        parent_logger (logging.Logger): Logger under which to re-emit
            (typically ``logging.getLogger("proto_tools.worker.{toolkit}")``).
        line (str): The raw tagged line, including the ``\x00LOG\x00`` prefix.
        buffer (collections.deque[str]): Ring buffer for the malformed-line
            fallback path.
    """
    from proto_tools.utils.logging_config import _TAG_PREFIX

    try:
        payload = json.loads(line[len(_TAG_PREFIX) :])
    except (json.JSONDecodeError, ValueError):
        _handle_raw_stderr_line(line, buffer, raw_tee=False)
        return
    record_name: str = payload.get("name", "unknown")
    # Strip subprocess-side "worker." prefix; parent_logger is already proto_tools.worker.{toolkit}, so the suffix re-attaches as proto_tools.worker.{toolkit}.{name}.
    suffix = record_name.removeprefix("worker.")
    target = parent_logger.getChild(suffix) if suffix else parent_logger
    level_name: str = payload.get("level", "INFO")
    # Map level name to int via attribute lookup (str→int via getLevelName is deprecated).
    level_attr = getattr(logging, level_name, None)
    level = level_attr if isinstance(level_attr, int) else logging.INFO
    msg: str = payload.get("msg", "")
    if payload.get("update_status", False) and hasattr(target, "update_status"):
        # A status reaches the spinner at any level; its level only decides which handlers log it.
        target.update_status("%s", msg, level=level)
    else:
        target.log(level, "%s", msg, extra={"update_status": bool(payload.get("update_status", False))})


def _drain_subprocess_stderr(
    stream: IO[str],
    parent_logger: logging.Logger,
    buffer: "collections.deque[str]",
    raw_tee: bool,
) -> None:
    """Read ``stream`` until EOF, demuxing each line to the appropriate path.

    Used by :meth:`PersistentWorker._drain_stderr` (long-lived worker) and by
    :meth:`ToolInstance._run_oneshot` (ephemeral subprocess) so both subprocess
    modes produce the same parent-side records and ring-buffer state.

    Args:
        stream (IO[str]): Subprocess stderr (text-mode pipe).
        parent_logger (logging.Logger): Logger under which to re-emit tagged
            records (children created via ``getChild``).
        buffer (collections.deque[str]): Bounded ring buffer for untagged lines.
        raw_tee (bool): If True, untagged lines are mirrored to parent stderr.
    """
    from proto_tools.utils.logging_config import _TAG_PREFIX

    for line in stream:
        if line.startswith(_TAG_PREFIX):
            _reemit_tagged_line(parent_logger, line, buffer)
            continue
        _handle_raw_stderr_line(line, buffer, raw_tee)


# ============================================================================
# Whitelist-based environment isolation
# ============================================================================

# Vars passed through from the parent process to tool subprocesses.
# Everything else is blocked; conda, jupyter, mamba, etc. never leak.
_BASE_PASSTHROUGH = {
    # Identity: many tools/libs resolve ~ or check $USER
    "HOME",
    "USER",
    "LOGNAME",
    # Locale: C extensions and text processing break without these
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_NUMERIC",
    "LC_TIME",
    "LC_COLLATE",
    "LC_MONETARY",
    "LC_PAPER",
    # Temp directories: subprocesses write scratch files here
    "TMPDIR",
    "TEMP",
    "TMP",
    # Shell: needed by subprocess.Popen when shell=True and by some tools
    "SHELL",
    # XDG dirs: model caches (HF, torch) respect these for default locations
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    # HuggingFace: model download paths
    "HF_HOME",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    # Model weights management
    "PROTO_HOME",
    "PROTO_MODEL_CACHE",
    # Accelerator kinds hidden from this process stay hidden in its workers
    "PROTO_HIDDEN_ACCELERATORS",
    # PyTorch on the Apple GPU: cpu fallback for missing ops, and the memory ceiling
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
    # Shared-download lock waits in standalone_helpers.sh (proto_with_lock)
    "PROTO_LOCK_POLL_SECONDS",
    "PROTO_LOCK_STALL_SECONDS",
    "PROTO_LOCK_TIMEOUT_SECONDS",
    "PROTO_DOWNLOAD_STALL_SECONDS",
    # uv package cache: a user-set value overrides our default
    "UV_CACHE_DIR",
    # JAX compilation cache: a user-set value overrides the model-cache default
    "JAX_COMPILATION_CACHE_DIR",
    # Network proxy: tools download model weights and need proxy config
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "GIT_SSL_CAINFO",
    "GIT_SSL_CAPATH",
    "PIP_CERT",
}

# Standard system binary dirs, always present in reconstructed PATH
_SYSTEM_PATH_DIRS = [
    "/usr/local/sbin",
    "/usr/local/bin",
    "/usr/sbin",
    "/usr/bin",
    "/sbin",
    "/bin",
]

# Prepended to PATH for GPU tools so nvcc/nvidia-smi are available
_CUDA_BIN_DIR = "/usr/local/cuda/bin"

# Shared helpers published to every tool subprocess. Tool envs don't contain proto_tools, so
# standalone scripts resolve `import standalone_helpers` via PYTHONPATH and setup.sh resolves
# `source standalone_helpers.sh` via PATH, both pointing here. Nothing is ever copied.
_STANDALONE_HELPERS_DIR = Path(__file__).parent / "standalone_helpers_source"


# Fallback locations searched if ldconfig is unavailable or doesn't list libcuda.
_DRIVER_LIB_FALLBACK_DIRS = (
    "/usr/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib/wsl/lib",
    "/lib64",
)


@functools.lru_cache(maxsize=1)
def _find_driver_lib_dir() -> str | None:
    """Locate the host directory containing ``libcuda.so.1`` (NVIDIA driver lib).

    Pip-bundled CUDA wheels never ship the driver lib (it must come from the
    installed driver). When ``[no_passthrough] LD_LIBRARY_PATH`` strips the
    parent's value to avoid ABI-shadowing pip-bundled libs, this helper finds
    just the driver dir so subprocesses can still ``dlopen`` it.

    Probes in order: ``ldconfig -p`` (canonical on bare metal), parent
    ``LD_LIBRARY_PATH`` entries (catches apptainer/singularity-style containers
    where the driver is bind-mounted under ``/.singularity.d/libs/`` or
    ``/usr/local/nvidia/lib*``), then hardcoded fallback dirs.

    Returns:
        str | None: Absolute path to the driver-lib directory, or ``None`` if
            not found.
    """
    try:
        out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL, timeout=2)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired, OSError):
        out = ""
    for line in out.splitlines():
        if "libcuda.so.1" not in line or "=>" not in line:
            continue
        _, lib_path = line.rsplit("=>", 1)
        p = Path(lib_path.strip())
        if p.exists():
            return str(p.parent)

    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if entry and (Path(entry) / "libcuda.so.1").exists():
            return entry

    for candidate in _DRIVER_LIB_FALLBACK_DIRS:
        if (Path(candidate) / "libcuda.so.1").exists():
            return candidate

    return None


def _parse_env_vars_file(
    path: Path | None,
) -> dict[str, list[str]]:
    """Parse a ``standalone/env_vars.txt`` file.

    Returns a dict with ``"passthrough"``, ``"set"``, and ``"no_passthrough"``
    keys.  ``passthrough`` and ``no_passthrough`` map to variable names;
    ``set`` maps to ``KEY=VALUE`` strings.  Missing or empty files return
    empty lists for all sections.

    Args:
        path (Path | None): Path to the ``env_vars.txt`` file, or None.

    File format::

        [passthrough]
        HF_TOKEN
        HUGGING_FACE_HUB_TOKEN

        [set]
        MY_VAR=${VENV_PATH}/data

        [no_passthrough]
        LD_LIBRARY_PATH

    ``[no_passthrough]`` blocks the parent process's value for the named
    var from leaking into the subprocess: the whitelisted parent copy
    is skipped, and for ``LD_LIBRARY_PATH`` neither the parent's value
    nor ``$CONDA_PREFIX/lib`` get appended.  The host directory holding
    ``libcuda.so.1`` is still appended (driver libs are never bundled
    in pip wheels), so opting out doesn't break GPU access on hosts
    that rely on the system driver.  ``[set]`` values still apply.
    Use this for tools whose pip-bundled libs (e.g. JAX's RPATH'd
    CUDA wheels) get ABI-shadowed by the parent's libs.

    Lines starting with ``#`` are comments.  Blank lines are ignored.
    """
    result: dict[str, list[str]] = {"passthrough": [], "set": [], "no_passthrough": []}
    if path is None or not path.exists():
        return result

    current_section: str | None = None
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].lower()
            if section in result:
                current_section = section
            else:
                logger.warning("Unknown section %r in %s, ignoring", section, path)
                current_section = None
            continue
        if current_section is not None:
            result[current_section].append(line)
    return result


def standalone_helpers_dir() -> Path:
    """Return the helpers directory published to tool subprocesses.

    Returns:
        Path: The ``standalone_helpers_source`` directory inside the installed package.

    Raises:
        RuntimeError: If the directory or its package is missing, which means a broken or
            partial proto_tools install rather than anything wrong with the tool.
    """
    if not (_STANDALONE_HELPERS_DIR / "standalone_helpers" / "__init__.py").is_file():
        raise RuntimeError(
            f"Shared standalone helpers are missing from {_STANDALONE_HELPERS_DIR}. "
            'This means a broken or partial proto_tools install; reinstall with `pip install -e ".[dev]"`.'
        )
    return _STANDALONE_HELPERS_DIR


def _jax_compilation_cache_dir(toolkit: str, cache_mode: str, tool_env_path: Path | str | None) -> str | None:
    """Return the directory for ``toolkit``'s persistent JAX compilation cache, or ``None`` to leave it off.

    JAX reads ``JAX_COMPILATION_CACHE_DIR`` at import, so setting it on the subprocess env caches
    compiled XLA executables for the worker and for any process it launches, such as AlphaFold3's
    per-call ``run_alphafold.py``. Entries are keyed on the program, device kind, and JAX/XLA
    versions, so a stale entry is a cache miss, never a wrong result. The cache follows
    ``PROTO_MODEL_CACHE`` so it outlives env rebuilds and, on Modal, sits on the shared volume.

    Args:
        toolkit (str): Toolkit name, used as the cache subdirectory.
        cache_mode (str): Resolved ``PROTO_MODEL_CACHE`` value: a directory, ``"IN_ENV"``, or ``"NONE"``.
        tool_env_path (Path | str | None): The tool's venv, used by ``IN_ENV`` mode.

    Returns:
        str | None: The cache directory, or ``None`` when ``PROTO_JAX_COMPILATION_CACHE=0``,
            ``PROTO_MODEL_CACHE=NONE``, or ``IN_ENV`` mode has no venv.
    """
    if os.environ.get("PROTO_JAX_COMPILATION_CACHE") == "0" or cache_mode == "NONE":
        return None
    if cache_mode == "IN_ENV":
        return str(Path(tool_env_path) / "jax_cache") if tool_env_path else None
    return str(Path(cache_mode) / weights_key(toolkit) / "jax_cache")


def _compile_cache_dir(toolkit: str, cache_mode: str, tool_env_path: Path | str | None) -> Path | None:
    """Return the folder for ``toolkit``'s JIT and compile caches, or ``None`` to leave them alone.

    Follows ``PROTO_MODEL_CACHE`` like the JAX cache: ``{cache}/{weights_key}/compile_cache`` in path
    mode, ``{venv}/compile_cache`` in ``IN_ENV`` mode, and nothing in ``NONE`` mode, where the
    libraries keep their own defaults.

    Args:
        toolkit (str): Toolkit name.
        cache_mode (str): Resolved ``PROTO_MODEL_CACHE`` value: a directory, ``"IN_ENV"``, or ``"NONE"``.
        tool_env_path (Path | str | None): The tool's venv, used by ``IN_ENV`` mode.

    Returns:
        Path | None: The compile-cache folder, or ``None``.
    """
    if cache_mode == "NONE":
        return None
    if cache_mode == "IN_ENV":
        return Path(tool_env_path) / "compile_cache" if tool_env_path else None
    return Path(cache_mode) / weights_key(toolkit) / "compile_cache"


def _download_dirs(toolkit: str | None, env: Mapping[str, str], tool_env_path: Path | str | None) -> list[Path]:
    """Return the folders a worker downloads weights into, for ``ProgressDeadline`` to watch.

    These are ``HF_HOME``, ``TORCH_HOME``, and the toolkit's weights directory, resolved as
    ``resolve_weights_dir`` resolves it in the worker. Compile caches are left out so JIT compile
    time stays charged to the timeout.

    Args:
        toolkit (str | None): Toolkit name, or None for a subprocess not tied to one.
        env (Mapping[str, str]): The subprocess environment from ``_build_subprocess_env``.
        tool_env_path (Path | str | None): The tool's venv.

    Returns:
        list[Path]: The download folders. Some may not exist yet.
    """
    dirs = [Path(env[var]) for var in ("HF_HOME", "TORCH_HOME") if env.get(var)]
    if toolkit is None:
        return dirs
    from proto_tools.utils.proto_home import get_proto_home

    override = env.get(f"PROTO_{toolkit.upper()}_WEIGHTS_DIR")
    cache_mode = env.get("PROTO_MODEL_CACHE") or str(get_proto_home() / "proto_model_cache")
    if override:
        dirs.append(Path(override))
    elif cache_mode in ("IN_ENV", "NONE"):
        if tool_env_path:
            dirs.append(Path(tool_env_path) / ("model_weight_cache" if cache_mode == "IN_ENV" else "weights"))
    else:
        dirs.append(Path(cache_mode) / toolkit / "weights")
    return dirs


def _build_subprocess_env(
    device: str = "cpu",
    tool_env_path: Path | str | None = None,
    tool_env_vars: dict[str, list[str]] | None = None,
    env_overrides: dict[str, str] | None = None,
    pin_visible_devices: bool = False,
    toolkit: str | None = None,
) -> dict[str, str]:
    """Build a clean env dict for subprocess execution.

    Start with an empty dictionary and copy only allowed variables from the
    parent. This keeps host-specific conda, Jupyter, and mamba settings out
    of isolated tool environments.

    Args:
        device (str): Target device (``"cpu"``, ``"cuda"``, ``"cuda:0"``, ``"mps"``, etc.).
        tool_env_path (Path | str | None): Path to the tool's isolated venv.
        tool_env_vars (dict[str, list[str]] | None): Parsed env_vars.txt contents.
        env_overrides (dict[str, str] | None): Caller-supplied env vars applied
            as the final layer, after every other source. Takes precedence over
            passthroughs, ``env_vars.txt``, and tool-cache defaults. Used by
            ToolPool's CPU fan-out path to pin per-worker
            ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` / etc., but available to
            any caller that needs to override a specific variable for one
            worker subprocess.
        pin_visible_devices (bool): Apply the device kind's ``pin_env`` instead of passing the parent's
            visibility through: a cuda worker sees only its physical GPU(s), as local cuda:0..N-1, and an
            mps worker is unchanged. A pinned cpu worker gets every kind's ``hide_env``.
        toolkit (str | None): Name of the toolkit running in the subprocess, used to choose its
            JAX compilation cache directory. If ``None``, leave the cache disabled.
    """
    from proto_tools.utils.device import ACCELERATOR_KINDS, accelerator_probe, parse_device_string
    from proto_tools.utils.foundation_env import active_foundation_bin
    from proto_tools.utils.system_info import capture_subprocess_env

    env: dict[str, str] = {}
    spec = parse_device_string(device)
    # cuda settings apply to a cuda worker, and to an unpinned cpu worker, which may move onto a GPU in-process
    reaches_cuda = spec.kind == "cuda" or (spec.kind == "cpu" and not pin_visible_devices)

    # Vars in [no_passthrough] don't inherit anything from the parent.
    no_passthrough = set((tool_env_vars or {}).get("no_passthrough", []))

    # Copy only whitelisted vars from parent
    for var in _BASE_PASSTHROUGH:
        if var in no_passthrough:
            continue
        val = os.environ.get(var)
        if val is not None:
            env[var] = val

    # Disable user-site packages explicitly. Python can add them to sys.path even inside
    # the venv, allowing incompatible host packages to shadow the tool's dependencies.
    # Filtering inherited variables alone does not prevent this. This matches python -s.
    env["PYTHONNOUSERSITE"] = "1"

    # Ensure HF_TOKEN is explicitly set even if the token was stored
    # in a file (~/.cache/huggingface/token or ~/.git-credentials).
    # Subprocesses may have a different HF_HOME, so file-based tokens
    # wouldn't be found at the redirected path.
    if "HF_TOKEN" not in env:
        from proto_tools.utils.auth import resolve_hf_token

        token = resolve_hf_token()
        if token:
            env["HF_TOKEN"] = token

    # Pass through per-tool weight directory overrides
    env.update(
        {var: val for var, val in os.environ.items() if var.startswith("PROTO_") and var.endswith("_WEIGHTS_DIR")}
    )

    # Reconstruct PATH: venv/bin > cuda/bin (GPU) > parent PATH > system dirs > foundation_env/bin.
    path_parts: list[str] = []
    if tool_env_path:
        path_parts.append(str(Path(tool_env_path) / "bin"))
    if spec.kind == "cuda":
        path_parts.append(_CUDA_BIN_DIR)
    for p in os.environ.get("PATH", "").split(":"):
        if p and p not in path_parts:
            path_parts.append(p)
    for d in _SYSTEM_PATH_DIRS:
        if d not in path_parts:
            path_parts.append(d)
    # Last, so it only fills gaps: Triton and torch inductor call gcc at run time, and a host that
    # needed the foundation env may have no compiler at all. Ahead of the host it would shadow a
    # working host gcc/curl/binutils with conda-forge builds (glibc 2.34 sysroot, gcc newer than
    # nvcc accepts, conda's CA bundle). setup.sh still gets it first (ToolInstance setup).
    foundation_bin = active_foundation_bin()
    if foundation_bin is not None and str(foundation_bin) not in path_parts:
        path_parts.append(str(foundation_bin))
    env["PATH"] = ":".join(path_parts)

    # The CUDA runtime numbers GPUs (and reads CUDA_VISIBLE_DEVICES) in nvidia-smi's PCI order, not fastest first.
    if reaches_cuda:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    # Pinned workers see only their device(s) through the kind's pin_env; else the parent's visibility passes through.
    if pin_visible_devices and spec.kind == "cpu":
        for kind in ACCELERATOR_KINDS:
            env.update(accelerator_probe(kind).hide_env())
        env["JAX_PLATFORMS"] = "cpu"  # JAX initializes on CPU only, whatever accelerator plugins it has
    elif pin_visible_devices and spec.kind in ACCELERATOR_KINDS:
        indices = range(spec.count) if spec.devices is None else [int(d.rpartition(":")[2]) for d in spec.devices]
        env.update(accelerator_probe(spec.kind).pin_env(list(indices)))
    else:
        parent_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if parent_cvd is not None:
            env["CUDA_VISIBLE_DEVICES"] = parent_cvd

    # Generous timeouts for pip/uv; NFS extraction can exceed the defaults
    env.setdefault("UV_HTTP_TIMEOUT", "300")
    env.setdefault("PIP_DEFAULT_TIMEOUT", "300")

    # uv's cache lives under PROTO_HOME (a UV_CACHE_DIR from _BASE_PASSTHROUGH wins). Envs hardlink
    # their packages from it, so it is pruned, never deleted. pip copies rather than links, so its
    # cache would only spare a re-download, and it is off.
    from proto_tools.utils.proto_home import get_proto_home

    env.setdefault("UV_CACHE_DIR", str(get_proto_home() / "uv_cache"))
    env.setdefault("PIP_NO_CACHE_DIR", "1")

    # Prevent JAX from preallocating GPU memory at import time (harmless for PyTorch)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

    # Always propagate PROTO_HOME so standalone helpers resolve the same root
    if "PROTO_HOME" not in env:
        env["PROTO_HOME"] = str(get_proto_home())

    # Set HF_HOME and TORCH_HOME based on PROTO_MODEL_CACHE
    # Default: PROTO_HOME/proto_model_cache/ directory (survives env rebuilds)
    _default_cache = str(get_proto_home() / "proto_model_cache")
    cache_mode = env.get("PROTO_MODEL_CACHE", _default_cache)
    if cache_mode == "IN_ENV":
        # Each tool stores weights in its own venv
        if tool_env_path:
            env["HF_HOME"] = str(Path(tool_env_path) / "cache" / "huggingface")
            env["TORCH_HOME"] = str(Path(tool_env_path) / "cache" / "torch")
    elif cache_mode == "NONE":
        pass  # HF_HOME already copied from parent via _BASE_PASSTHROUGH
    else:
        # Absolute or relative path → shared directory
        cache_path = Path(cache_mode)
        if toolkit:
            # Per-toolkit layout: every framework cache lives under {cache}/{weights_key}/
            env.update(toolkit_cache_env(toolkit, cache_path))
        else:
            # A subprocess not tied to a toolkit gets a shared cache at the root
            env["HF_HOME"] = str(cache_path / "huggingface")
            if tool_env_path:
                env["TORCH_HOME"] = str(cache_path / "torch")

    if toolkit and "JAX_COMPILATION_CACHE_DIR" not in env:
        jax_cache = _jax_compilation_cache_dir(toolkit, cache_mode, tool_env_path)
        if jax_cache:
            env["JAX_COMPILATION_CACHE_DIR"] = jax_cache

    # JIT/compile caches go under PROTO_HOME rather than ~ or /tmp: toolkit-specific ones in the
    # toolkit's folder, general ones (CUDA driver JIT) in one per-user folder. A value the user set
    # in their shell still wins; NONE mode leaves the library defaults.
    compile_dir = _compile_cache_dir(toolkit, cache_mode, tool_env_path) if toolkit else None
    defaults = compile_cache_env(compile_dir) if compile_dir is not None else {}
    if cache_mode != "NONE":
        defaults |= compile_cache_env(get_proto_home() / "compile_cache", GENERAL_COMPILE_CACHE_VARS)
    for var in (*COMPILE_CACHE_VARS, *GENERAL_COMPILE_CACHE_VARS):
        value = os.environ.get(var) or defaults.get(var)
        if value:
            env[var] = value

    # Inject compute environment detection (hardware-aware PyTorch/JAX specs)
    from proto_tools.utils.compute_deps import detect_compute_environment

    compute_env = detect_compute_environment()
    env.update(compute_env)

    # Apply tool-specific env vars from env_vars.txt
    if tool_env_vars:
        venv_str = str(Path(tool_env_path)) if tool_env_path else ""

        for var_name in tool_env_vars.get("passthrough", []):
            val = os.environ.get(var_name)
            if val is not None:
                env[var_name] = val
            else:
                logger.debug(
                    "env_vars.txt requests passthrough of %r but it is not set in the parent environment",
                    var_name,
                )

        for entry in tool_env_vars.get("set", []):
            if "=" not in entry:
                logger.warning("Malformed [set] entry in env_vars.txt: %r", entry)
                continue
            key, val = entry.split("=", 1)
            env[key] = val.replace("${VENV_PATH}", venv_str)

    # Point CONDA_PREFIX and VIRTUAL_ENV at tool env (read parent first for conda/lib below)
    parent_conda_prefix = os.environ.get("CONDA_PREFIX")
    if tool_env_path:
        env["CONDA_PREFIX"] = str(Path(tool_env_path))
        env["VIRTUAL_ENV"] = str(Path(tool_env_path))

    # Build LD_LIBRARY_PATH: tool [set] > tool env /lib > parent LD > conda/lib
    # (parent LD and conda /lib are skipped if LD_LIBRARY_PATH is in [no_passthrough];
    # in that case just the host driver-lib dir is appended so libcuda.so.1 still resolves)
    ld_parts: list[str] = []
    ld_no_passthrough = "LD_LIBRARY_PATH" in no_passthrough

    # Tool-specific [set] LD_LIBRARY_PATH goes first (already in env from step 6)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        ld_parts.extend(existing_ld.split(":"))

    # The conda/lib appended below is the *outer* env (CONDA_PREFIX is read
    # before it's repointed at the tool env), so the tool's own shared libs
    # (libgfortran, libgomp) only reach the loader if we add its /lib here.
    if tool_env_path:
        tool_env_lib = str(Path(tool_env_path) / "lib")
        if tool_env_lib not in ld_parts:
            ld_parts.append(tool_env_lib)

    if not ld_no_passthrough:
        # Parent LD_LIBRARY_PATH (NVIDIA driver, CUDA, module-loaded libs, MKL, etc.)
        parent_ld = os.environ.get("LD_LIBRARY_PATH", "")
        for p in parent_ld.split(":"):
            if p and p not in ld_parts:
                ld_parts.append(p)

        # Conda shared libs (libgomp, libstdc++, etc.), may not be in parent LD
        if parent_conda_prefix:
            conda_lib = str(Path(parent_conda_prefix) / "lib")
            if conda_lib not in ld_parts:
                ld_parts.append(conda_lib)
    else:
        # libcuda.so.1 (host driver lib) is never in pip wheels; append just its dir.
        driver_dir = _find_driver_lib_dir()
        if driver_dir:
            if driver_dir not in ld_parts:
                ld_parts.append(driver_dir)
        else:
            logger.warning(
                "Could not locate libcuda.so.1 via ldconfig, parent LD_LIBRARY_PATH, "
                "or fallback dirs %s; subprocess may fail to load the CUDA driver. "
                "This is expected on hosts where pip-bundled CUDA wheels are "
                "self-sufficient (e.g. on some managed GPU platforms).",
                list(_DRIVER_LIB_FALLBACK_DIRS),
            )

    if ld_parts:
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    else:
        env.pop("LD_LIBRARY_PATH", None)

    # Publish the shared helpers. Applied after env_vars.txt [set] so a tool can't clobber them.
    helpers_dir = str(standalone_helpers_dir())
    env["PROTO_STANDALONE_HELPERS_DIR"] = helpers_dir
    env["PATH"] = f"{env['PATH']}:{helpers_dir}" if env.get("PATH") else helpers_dir
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{helpers_dir}:{existing_pythonpath}" if existing_pythonpath else helpers_dir

    # Caller-supplied overrides (applied last so they win over every other source).
    if env_overrides:
        env.update(env_overrides)

    # Capture for environment reporting
    capture_subprocess_env(env)

    return env


class PersistentWorker:
    """Keep a tool subprocess alive to exchange JSON requests and responses.

    Requests arrive on stdin and responses return on stdout.

    The subprocess runs ``_worker_bootstrap.py`` inside a tool's venv,
    which discovers and imports the tool's standalone script module. The
    model loads once on first request and stays resident for subsequent calls.

    Parameters
    ----------
    toolkit : str
        Name of the tool (e.g. ``"esm2"``, ``"blast"``).
    env_path : Path
        Path to the tool's environment (e.g. ``tool_envs/esm2_env``).
    script_path : Path
        Path to the standalone script (e.g. ``standalone/inference.py``).
    device : str
        Device string (``"cpu"``, ``"cuda"``, ``"cuda:0"``, etc.).
    tool_env_vars : dict | None
        Parsed env_vars.txt contents for this tool.
    verbose : int
        Effective verbosity on the 0-3 scale (already merged with
        ``PROTO_WORKER_VERBOSE`` by the caller). Drives both the parent-side
        log level on ``proto_tools.worker.{toolkit}`` and whether untagged
        subprocess stderr is also written to the parent's ``sys.stderr``. Read
        this once at construction so changes to environment variables cannot
        alter the drain thread's setting during a run.
    env_overrides : dict | None
        Caller-supplied env vars applied as the final layer when the worker
        subprocess is spawned. Used by ToolPool's CPU fan-out path to pin
        per-worker thread budgets such as ``OMP_NUM_THREADS``. Other callers
        can use it to override individual variables too.
    """

    def __init__(
        self,
        toolkit: str,
        env_path: Path,
        script_path: Path,
        device: str = "cpu",
        tool_env_vars: dict[str, list[str]] | None = None,
        verbose: int = 0,
        env_overrides: dict[str, str] | None = None,
        pin_visible_devices: bool = False,
    ) -> None:
        """Initialize PersistentWorker."""
        self.toolkit = toolkit
        self.env_path = env_path
        self.script_path = script_path
        self.device = device
        self.tool_env_vars = tool_env_vars
        self._verbose = verbose
        self._env_overrides = env_overrides
        # When True, spawn with CUDA_VISIBLE_DEVICES restricted to ``device``'s physical GPU(s) (local cuda:0..N-1).
        self._pin_visible_devices = pin_visible_devices
        self._process: subprocess.Popen | None = None  # type: ignore[type-arg]
        self._lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        # Bounded ring buffer for crash context; size from PROTO_WORKER_STDERR_BUFFER_LINES (default 20).
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=_stderr_buffer_lines())
        # Folders the worker downloads weights into, and the deadline of the request in flight.
        self._download_dirs: list[Path] = []
        self._deadline: ProgressDeadline | None = None

    @property
    def alive(self) -> bool:
        """Check if the worker subprocess is running."""
        return self._process is not None and self._process.poll() is None

    def _crash_context(self) -> str:
        """Return ``"process exit=X; last stderr: Y"`` for embedding in error messages."""
        exit_code = self._process.poll() if self._process is not None else "no-process"
        # Buffer is a bounded deque (default 20 lines); join the whole thing.
        stderr_tail = " | ".join(self._stderr_lines) or "<no stderr>"
        return f"process exit={exit_code}; last stderr: {stderr_tail}"

    def _drain_stderr(self) -> None:
        """Drain this worker's stderr via the shared :func:`_drain_subprocess_stderr` helper.

        Applies ``self._verbose`` to the ``proto_tools`` console StreamHandler so
        records visible in the terminal match the documented level mapping
        (0=WARNING, 1=INFO, 2=DEBUG, 3=DEBUG+raw_tee). The toolkit logger stays
        at DEBUG so all records still propagate to file handlers and to
        :class:`SpinnerFromLogsHandler` for spinner takeover.
        """
        if self._process is None or self._process.stderr is None:
            return
        parent_logger = logging.getLogger(f"proto_tools.worker.{self.toolkit}")
        _apply_verbose_to_console_handlers(self._verbose)
        raw_tee = self._verbose >= 3
        _drain_subprocess_stderr(self._process.stderr, parent_logger, self._stderr_lines, raw_tee)

    def start(self) -> None:
        """Spawn the worker subprocess if not already running."""
        if self.alive:
            return

        python_exe = str(self.env_path / "bin" / "python")
        bootstrap = str(Path(__file__).parent / "_worker_bootstrap.py")
        env = _build_subprocess_env(
            self.device,
            tool_env_path=self.env_path,
            tool_env_vars=self.tool_env_vars,
            env_overrides=self._env_overrides,
            pin_visible_devices=self._pin_visible_devices,
            toolkit=self.toolkit,
        )
        env["TOOL_VENV_PATH"] = str(self.env_path)
        self._download_dirs = _download_dirs(self.toolkit, env, self.env_path)

        logger.debug(
            "Starting persistent worker for %s (script=%s, device=%s)",
            self.toolkit,
            self.script_path,
            self.device,
        )

        self._stderr_lines.clear()
        self._process = subprocess.Popen(
            [python_exe, bootstrap, str(self.script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            bufsize=1,  # line-buffered
            start_new_session=True,  # own process group for clean shutdown
        )

        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def send(
        self,
        input_dict: dict[str, Any],
        *,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Send a request to the worker and return the response.

        Thread-safe. Only one request at a time.

        Args:
            input_dict (dict[str, Any]): JSON-serializable input for the standalone script.
            timeout (int | None): Maximum seconds to wait for a response, not counting time in
                which the worker's weight downloads grew (see ``ProgressDeadline``). None means
                block indefinitely. On timeout the worker is killed and TimeoutError is raised.

        Returns:
            dict[str, Any]: The script's JSON output.

        Raises:
            RuntimeError: If the worker crashes or returns an error.
            TimeoutError: If the worker does not respond within *timeout* seconds.
        """
        with self._lock:
            if not self.alive:
                self.start()

            if self._process is None or self._process.stdin is None or self._process.stdout is None:
                raise RuntimeError(f"{self.toolkit} worker not ready ({self._crash_context()})")

            request_id = uuid.uuid4().hex[:8]
            request = {"id": request_id, "input": input_dict}
            request_line = json.dumps(request, separators=(",", ":")) + "\n"

            try:
                self._process.stdin.write(request_line)
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(
                    f"{self.toolkit} worker crashed sending request {request_id} ({self._crash_context()})"
                ) from exc

            # Kill the worker if we fail to read a matching response. The worker is in its own
            # process group and survives parent-side cancellation by the host platform;
            # without this, the worker's late response sits in the pipe and corrupts the next send.
            response_matched = False
            self._deadline = None
            try:
                with self._request_heartbeat(request_id, watch_downloads=timeout is None):
                    response = self._read_response(request_id, timeout)

                if response.get("id") != request_id:
                    raise RuntimeError(
                        f"{self.toolkit} worker returned mismatched id "
                        f"(expected {request_id}, got {response.get('id')}); {self._crash_context()}"
                    )
                response_matched = True
            finally:
                if not response_matched:
                    self.stop()

            if "error" in response:
                # Capture crash context before any stop() (which clears the process state it reads).
                error_context = self._crash_context()
                from proto_tools.utils.device import leaves_worker_unusable

                # An acquisition failure (the backend caches it) or a context-destroying runtime fault
                # both leave this process failing every later request. Tear it down so the next dispatch
                # (e.g. a registry retry) cold-starts a fresh worker instead.
                if leaves_worker_unusable(response["error"]):
                    self.stop()
                raise RuntimeError(
                    f"{self.toolkit} worker error for request {request_id}: {response['error']}; {error_context}"
                )

            return response["result"]  # type: ignore[no-any-return]

    def _read_response(self, request_id: str, timeout: int | None) -> dict[str, Any]:
        """Read one framed worker response, bounding the whole wait by *timeout* (None = block)."""
        if timeout is None:
            return self._read_response_blocking(request_id)
        return self._read_response_deadline(request_id, timeout)

    def _read_response_blocking(self, request_id: str) -> dict[str, Any]:
        """Read a buffered response without a deadline when no timeout is set."""
        assert self._process is not None and self._process.stdout is not None
        # Header is PROTO_LENGTH:<n> (pipe payload) or PROTO_FILE:<path> (temp-file payload).
        # Proto-tools logs go to stderr. Skip unrelated stdout until a response header arrives.
        while True:
            header_line = self._process.stdout.readline()
            if not header_line:
                raise RuntimeError(
                    f"{self.toolkit} worker closed stdout before responding to request {request_id} "
                    f"({self._crash_context()})"
                )
            header_line = header_line.strip()
            if header_line.startswith(("PROTO_LENGTH:", "PROTO_FILE:")):
                break

        if header_line.startswith("PROTO_FILE:"):
            return self._read_file_payload(header_line)

        try:
            json_length = int(header_line.split(":", 1)[1])
        except (ValueError, IndexError) as exc:
            raise RuntimeError(
                f"{self.toolkit} worker sent invalid LENGTH header {header_line!r} "
                f"for request {request_id} ({self._crash_context()})"
            ) from exc

        response_bytes = self._process.stdout.read(json_length)
        if len(response_bytes) != json_length:
            raise RuntimeError(
                f"{self.toolkit} worker sent incomplete JSON for request {request_id}: "
                f"expected {json_length} bytes, got {len(response_bytes)} ({self._crash_context()})"
            )
        return self._decode_body(request_id, response_bytes)

    def _read_response_deadline(self, request_id: str, timeout: int) -> dict[str, Any]:
        """Read a response from stdout while enforcing the request deadline.

        Read raw bytes and identify response headers directly. Using ``select``
        with the buffered text stream could block inside ``readline()`` after
        partial third-party output, preventing the timeout from taking effect.
        """
        assert self._process is not None and self._process.stdout is not None
        fd = self._process.stdout.fileno()
        buf = bytearray()

        # Wait for the response header while computation or initial downloads run.
        # Skip unrelated lines and pause the execution deadline while downloads progress.
        deadline = self._deadline = ProgressDeadline(timeout, self._download_dirs, label=self.toolkit)
        header_line = None
        while header_line is None:
            nl = buf.find(b"\n")
            if nl != -1:
                line = buf[:nl].decode("utf-8", "replace").strip()
                del buf[: nl + 1]
                if line.startswith(("PROTO_LENGTH:", "PROTO_FILE:")):
                    header_line = line
                continue  # Scan the remaining buffered bytes before waiting for more.
            deadline.tick()
            if deadline.expired():
                raise TimeoutError(
                    f"{self.toolkit} worker timed out waiting for response to request {request_id} "
                    f"after {timeout}s{deadline.timeout_note()}"
                )
            if not select.select([fd], [], [], deadline.wait_slice())[0]:
                continue
            chunk = os.read(fd, _READ_CHUNK)
            if not chunk:
                raise RuntimeError(
                    f"{self.toolkit} worker closed stdout before responding to request {request_id} "
                    f"({self._crash_context()})"
                )
            buf.extend(chunk)

        if header_line.startswith("PROTO_FILE:"):
            return self._read_file_payload(header_line)

        try:
            json_length = int(header_line.split(":", 1)[1])
        except (ValueError, IndexError) as exc:
            raise RuntimeError(
                f"{self.toolkit} worker sent invalid LENGTH header {header_line!r} "
                f"for request {request_id} ({self._crash_context()})"
            ) from exc

        # Computation is finished. Allow a separate short window to transfer the response body,
        # including large results that arrive just before the execution deadline.
        body_deadline = time.monotonic() + _BODY_GRACE_SECONDS
        while len(buf) < json_length:
            remaining = body_deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                break
            chunk = os.read(fd, min(_READ_CHUNK, json_length - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)

        if len(buf) < json_length:
            raise RuntimeError(
                f"{self.toolkit} worker sent incomplete JSON for request {request_id}: "
                f"expected {json_length} bytes, got {len(buf)} ({self._crash_context()})"
            )
        # Body is ASCII (bootstrap serializes with ensure_ascii=True), so PROTO_LENGTH counts bytes.
        return self._decode_body(request_id, bytes(buf[:json_length]))

    def _read_file_payload(self, header_line: str) -> dict[str, Any]:
        """Read and unlink a PROTO_FILE temp payload (shared by both read paths)."""
        file_path = header_line.split(":", 1)[1]
        if not file_path.startswith(tempfile.gettempdir()):
            logger.warning(
                "Worker for %s sent file path outside temp directory: %s",
                self.toolkit,
                file_path,
            )
        try:
            with open(file_path) as f:
                return json.load(f)  # type: ignore[no-any-return]
        finally:
            with contextlib.suppress(OSError):
                os.unlink(file_path)

    def _decode_body(self, request_id: str, response_bytes: bytes | str) -> dict[str, Any]:
        """Parse a PROTO_LENGTH JSON body, raising RuntimeError on malformed payloads."""
        try:
            return json.loads(response_bytes)  # type: ignore[no-any-return]
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{self.toolkit} worker returned invalid JSON for request {request_id} "
                f"({self._crash_context()}); payload: {response_bytes!r}"
            ) from exc

    def _killpg(self, sig: int) -> None:
        """Send *sig* to the worker's process group, ignoring already-dead."""
        with contextlib.suppress(OSError):
            assert self._process is not None
            os.killpg(self._process.pid, sig)

    @contextlib.contextmanager
    def _request_heartbeat(self, request_id: str, *, watch_downloads: bool = False) -> Iterator[None]:
        """Log a WARNING for as long as a request stays in flight past the heartbeat interval.

        A daemon thread reports elapsed time every ``interval`` seconds until
        the request finishes. This keeps long or stalled model loads and
        inference visible when INFO and DEBUG logs are hidden.

        Report active weight downloads separately, using the request deadline
        to track them. When no timeout is set, ``watch_downloads`` checks the
        download directories instead. An interval of 0 or less disables the
        heartbeat.
        """
        interval = _heartbeat_interval_seconds()
        if interval <= 0:
            yield
            return
        done = threading.Event()
        start = time.monotonic()

        def _beat() -> None:
            watch = DownloadWatch(self._download_dirs) if watch_downloads else None
            if watch is not None:
                watch.grew()  # baseline
            while not done.wait(interval):
                deadline = self._deadline
                if deadline is not None and deadline.downloading:
                    logger.warning(
                        "Downloading weights for %s: %.0fs elapsed (request %s, %.0fs downloading).",
                        self.toolkit,
                        time.monotonic() - start,
                        request_id,
                        deadline.download_seconds,
                    )
                    continue
                if watch is not None and watch.grew():
                    logger.warning(
                        "Downloading weights for %s: %.0fs elapsed (request %s).",
                        self.toolkit,
                        time.monotonic() - start,
                        request_id,
                    )
                    continue
                logger.warning(
                    "Worker for %s still running after %.0fs (request %s, no response yet); worker may be wedged.",
                    self.toolkit,
                    time.monotonic() - start,
                    request_id,
                )

        thread = threading.Thread(target=_beat, name=f"worker-heartbeat-{self.toolkit}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join(timeout=1.0)

    def stop(self) -> None:
        """Terminate the worker and all of its child processes.

        Never raise during cleanup. A worker that remains after SIGTERM and
        SIGKILL is in uninterruptible kernel sleep, often inside a GPU driver
        call. The parent cannot reap it until the system call returns or the
        container exits. Log that condition rather than letting cleanup
        ``TimeoutExpired`` replace the caller's original error.
        """
        if self._process is not None:
            t0 = time.monotonic()
            try:
                if self._process.stdin and not self._process.stdin.closed:
                    self._process.stdin.close()
                self._killpg(signal.SIGTERM)  # graceful shutdown
                self._process.wait(timeout=10)
            except Exception:
                logger.warning(
                    "Worker for %s did not stop cleanly on SIGTERM; escalating to SIGKILL.",
                    self.toolkit,
                )
                self._killpg(signal.SIGKILL)  # force kill
                try:
                    self._process.wait(timeout=5)  # reap zombie
                except Exception:
                    logger.warning(
                        "Worker for %s did not exit after SIGKILL; abandoning unreaped "
                        "process (pid=%s, likely wedged in a GPU driver call).",
                        self.toolkit,
                        self._process.pid,
                    )
            finally:
                for pipe in (self._process.stdout, self._process.stderr):
                    if pipe and not pipe.closed:
                        with contextlib.suppress(Exception):
                            pipe.close()
                self._process = None
                logger.debug("Stopped persistent worker for %s in %.1fs", self.toolkit, time.monotonic() - t0)
