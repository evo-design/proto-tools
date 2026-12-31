"""tests/tool_infra_tests/test_tool_instance.py.

Tests for ToolInstance.
"""

import contextlib
import errno
import logging
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from proto_tools.backends import REFERENCE
from proto_tools.tools.structure_prediction.esmfold2.esmfold2 import ESMFold2Config
from proto_tools.tools.structure_prediction.esmfold2.esmfold2_inversion_gradient import (
    ESMFold2InversionGradientConfig,
)
from proto_tools.utils import download_progress, tool_instance
from proto_tools.utils.base_config import DEFAULT_TIMEOUT
from proto_tools.utils.tool_instance import (
    UV_VERSION,
    ToolInstance,
    _active_cache,
    _instances,
    _persist_mode,
    _reload_changes,
    _run_setup_script,
    _scope_override,
)

# ── Helpers ─────────────────────────────────────────────────────────────────


def _make_fake_instance(
    toolkit: str = "esm2",
    device: str = "cpu",
    needs_warmup: bool = False,
    _tmp_dir: Path | None = None,
) -> ToolInstance:
    """Create a ToolInstance with fake paths, bypassing __init__.

    Parameters
    ----------
    toolkit : str
        Name of the tool
    device : str
        Device to use
    needs_warmup : bool
        If False (default), pre-mark the default config as warmed up,
        which disables warmup timeout. Set to True to test warmup behavior.
    _tmp_dir : Path | None
        If provided, use this as env_path (for marker file tests).
        Otherwise creates a temp directory.
    """
    inst = ToolInstance.__new__(ToolInstance)
    inst.toolkit = toolkit
    inst.backend = REFERENCE
    inst.qualified_name = toolkit
    inst.env_name = toolkit
    inst.device = device
    if _tmp_dir is not None:
        inst.env_path = _tmp_dir
    else:
        inst.env_path = Path(tempfile.mkdtemp(prefix="test_toolinstance_"))
    inst.script_path = Path("/fake/inference.py")
    inst._tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": []}
    inst._env_overrides = None
    inst._env_ready = True
    inst._cache_keys = set()
    inst._dm_name = None
    inst._instance_lock = threading.Lock()
    inst._worker = None
    inst._reload_params = {}
    inst._gpu_only = False
    inst._pin_visible_devices = False
    inst._worker_pinned = False

    # Pre-mark default config as warmed up unless testing warmup behavior
    if not needs_warmup:
        inst._mark_warmup_complete({})

    return inst


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def clear_instance_cache():
    """Ensure the singleton cache and build-failure set are clean for each test."""
    _instances.clear()
    ToolInstance._build_failures.clear()
    ToolInstance._env_build_locks.clear()
    _scope_override.set(None)
    _persist_mode.set(False)
    yield
    _scope_override.set(None)
    _persist_mode.set(False)
    # Also stop any workers that were created
    for inst in list(_instances.values()):
        inst.shutdown()
    _instances.clear()
    ToolInstance._build_failures.clear()
    ToolInstance._env_build_locks.clear()


# ── Singleton factory tests ─────────────────────────────────────────────────


@patch.object(ToolInstance, "__init__", return_value=None)
def test_get_returns_same_instance(mock_init: MagicMock):
    """ToolInstance.get() should return the same instance for same args."""
    inst1 = ToolInstance.get("esm2")
    inst2 = ToolInstance.get("esm2")
    assert inst1 is inst2
    assert mock_init.call_count == 1  # Only constructed once


@patch.object(ToolInstance, "__init__", return_value=None)
def test_get_different_tool_creates_new(mock_init: MagicMock):
    """Different tool name should create a new instance."""
    inst1 = ToolInstance.get("esm2")
    inst2 = ToolInstance.get("blast")
    assert inst1 is not inst2
    assert mock_init.call_count == 2


@patch.object(ToolInstance, "__init__", return_value=None)
def test_explicit_instance_name_creates_named_instance(mock_init: MagicMock):
    """Explicit instance_name caches under that name."""
    inst = ToolInstance.get("esm2", instance_name="my-esm2")
    assert "my-esm2" in _instances
    assert inst is _instances["my-esm2"]
    # Default key should not exist
    assert "esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_different_instance_names_create_separate_instances(mock_init: MagicMock):
    """Different instance_name values create separate instances."""
    inst1 = ToolInstance.get("esm2", instance_name="worker-1")
    inst2 = ToolInstance.get("esm2", instance_name="worker-2")
    assert inst1 is not inst2
    assert mock_init.call_count == 2
    assert "worker-1" in _instances
    assert "worker-2" in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_named_and_default_are_independent(mock_init: MagicMock):
    """A named instance and the default instance are separate objects."""
    default = ToolInstance.get("esm2")
    named = ToolInstance.get("esm2", instance_name="my-esm2")
    assert default is not named
    assert "esm2" in _instances
    assert "my-esm2" in _instances


def test_clear_all():
    """clear_all() should empty the cache."""
    with patch.object(ToolInstance, "__init__", return_value=None):
        ToolInstance.get("esm2")
        assert len(_instances) == 1
        ToolInstance.clear_all()
        assert len(_instances) == 0


# ── Tool name validation tests ──────────────────────────────────────────────


def test_valid_toolkit():
    """Known worker groups should validate."""
    assert ToolInstance._validate_toolkit("esm2") == "esm2"
    assert ToolInstance._validate_toolkit("blast") == "blast"


def test_invalid_toolkit():
    """Unknown worker groups should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid toolkit"):
        ToolInstance._validate_toolkit("nonexistent_tool_xyz")


def test_toolkit_normalization_accepts_tool_key():
    """A registered tool_key is accepted and resolves to its toolkit.

    The normalization helper looks up the tool_key in the registry and
    returns the parent directory name (the toolkit). Unknown strings
    pass through unchanged so downstream validation can surface errors.
    """
    # Unknown identifier passes through unchanged (validation surfaces downstream).
    assert ToolInstance._normalize_toolkit("esm2") == "esm2"
    assert ToolInstance._normalize_toolkit("unknown_xyz") == "unknown_xyz"

    # A registered tool_key resolves to its toolkit (folder name).
    # "pyrosetta-energy" lives under the pyrosetta/ toolkit directory.
    from proto_tools.tools.tool_registry import ToolRegistry

    if "pyrosetta-energy" in ToolRegistry._registry:
        assert ToolInstance._normalize_toolkit("pyrosetta-energy") == "pyrosetta"
    if "esm2-sample" in ToolRegistry._registry:
        assert ToolInstance._normalize_toolkit("esm2-sample") == "esm2"


# ── Script discovery tests ──────────────────────────────────────────────────


def test_find_script_inference():
    """Tools with inference.py should find it."""
    path = ToolInstance._find_script("esm2")
    assert path.name == "inference.py"
    assert path.exists()


def test_find_script_run():
    """Tools with run.py should find it."""
    path = ToolInstance._find_script("blast")
    assert path.name == "run.py"
    assert path.exists()


def test_find_script_nonexistent():
    """Should raise for nonexistent tools."""
    with pytest.raises(ValueError, match="No standalone script found"):
        ToolInstance._find_script("nonexistent_tool_xyz")


# ── run() method tests ──────────────────────────────────────────────────────


# ── dispatch() tests ────────────────────────────────────────────────────────


@patch.object(ToolInstance, "_oneshot")
@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_runs_oneshot_when_no_cache(mock_init: MagicMock, mock_oneshot: MagicMock):
    """dispatch() should use _oneshot when no cached instance exists."""
    mock_oneshot.return_value = {"result": "ok"}
    result = ToolInstance.dispatch("esm2", {"op": "score", "device": "cuda"})
    assert result == {"result": "ok"}
    mock_oneshot.assert_called_once_with(
        "esm2",
        {"op": "score", "device": "cuda"},
        backend=REFERENCE,
        script_path=None,
        verbose=False,
        timeout=DEFAULT_TIMEOUT,
    )


@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_uses_cached_instance(mock_init: MagicMock):
    """dispatch() should use a cached persistent instance when available."""
    inst = ToolInstance.get("esm2")
    inst.run = MagicMock(return_value={"result": "cached"})

    result = ToolInstance.dispatch("esm2", {"op": "score", "device": "cuda"})
    assert result == {"result": "cached"}
    inst.run.assert_called_once_with(
        {"op": "score", "device": "cuda"},
        script_path=None,
        verbose=False,
        timeout=DEFAULT_TIMEOUT,
        reload_on=None,
    )


@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_errors_on_unknown_instance_string(mock_init: MagicMock):
    """dispatch() raises ValueError when instance='K' is not cached and persist_mode is off."""
    # Cache under "esm2" (default key), but dispatch with a DIFFERENT key.
    inst = ToolInstance.get("esm2")
    inst.run = MagicMock()

    with pytest.raises(ValueError, match="No cached ToolInstance for instance_name='other-key'"):
        ToolInstance.dispatch("esm2", {"op": "score"}, instance="other-key")
    # The cached "esm2" entry must NOT have been consulted.
    inst.run.assert_not_called()


@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_with_string_instance_in_persist_mode_auto_creates(mock_init: MagicMock):
    """Inside ToolInstance.persist(), an unknown string auto-creates + registers under that key."""
    with patch.object(ToolInstance, "_ensure_env"):
        with ToolInstance.persist():
            with patch.object(ToolInstance, "run", return_value={"result": "created"}) as mock_run:
                result = ToolInstance.dispatch("esm2", {"op": "score"}, instance="fresh-key")
            assert result == {"result": "created"}
            # Must have been registered under the supplied string key in the active scope.
            assert "fresh-key" in _active_cache()
            mock_run.assert_called_once()


def test_dispatch_with_tool_instance_object():
    """dispatch() should use a ToolInstance object directly when passed."""
    inst = _make_fake_instance()
    inst.run = MagicMock(return_value={"result": "direct"})

    result = ToolInstance.dispatch("esm2", {"op": "score"}, instance=inst)
    assert result == {"result": "direct"}
    inst.run.assert_called_once_with(
        {"op": "score"},
        script_path=None,
        verbose=False,
        timeout=DEFAULT_TIMEOUT,
        reload_on=None,
    )


@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_passes_script_path(mock_init: MagicMock):
    """dispatch() should forward script_path and config-derived args to cached instance."""
    from proto_tools.utils.base_config import BaseConfig

    inst = ToolInstance.get("esm2")
    inst.run = MagicMock(return_value={"result": "ok"})

    cfg = BaseConfig(verbose=True)
    ToolInstance.dispatch("esm2", {}, script_path="/custom/script.py", config=cfg)
    inst.run.assert_called_once_with(
        {},
        script_path="/custom/script.py",
        verbose=True,
        timeout=DEFAULT_TIMEOUT,
        reload_on=set(),
    )


# ── _oneshot() tests ────────────────────────────────────────────────────────


@patch.object(ToolInstance, "_run_oneshot")
@patch.object(ToolInstance, "__init__", return_value=None)
def test_oneshot_does_not_cache(mock_init: MagicMock, mock_run: MagicMock):
    """_oneshot() should return the one-shot result without leaving anything in _instances."""
    mock_run.return_value = {"result": "ephemeral"}
    # Need script_path set for _oneshot to work
    with patch.object(ToolInstance, "script_path", Path("/fake/inference.py"), create=True):
        result = ToolInstance._oneshot("esm2", {"op": "score"})
    assert result == {"result": "ephemeral"}
    assert len(_instances) == 0


def test_oneshot_injects_tool_env_path():
    """_run_oneshot() should set TOOL_VENV_PATH in the subprocess env."""
    inst = _make_fake_instance()

    fake_proc = MagicMock()
    fake_proc.stderr = MagicMock()
    fake_proc.stderr.__iter__ = lambda self: iter([])
    fake_proc.wait.return_value = 0  # success; output.json read will fail and we suppress

    with (
        patch("proto_tools.utils.device._cuda_inventory", return_value=None),  # keep the GPU query off the mock
        patch("proto_tools.utils.tool_instance.subprocess.Popen", return_value=fake_proc) as mock_popen,
    ):
        # Will fail on output read, but we only care about the env arg
        with contextlib.suppress(Exception):
            inst._run_oneshot(
                {"op": "score"},
                script_path=Path("/fake/inference.py"),
            )

        env = mock_popen.call_args.kwargs["env"]
        assert env["TOOL_VENV_PATH"] == str(inst.env_path)


# ── persist_tool() tests ───────────────────────────────────────────────────


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persistent_cleans_up_on_exception(mock_init: MagicMock):
    """Instance should be removed even if an exception occurs."""
    with pytest.raises(RuntimeError, match="boom"), ToolInstance.persist_tool("esm2"):
        raise RuntimeError("boom")
    assert "esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persistent_calls_shutdown(mock_init: MagicMock):
    """Worker stop() should be called on exit."""
    with ToolInstance.persist_tool("esm2") as inst:
        mock_worker = MagicMock()
        inst._worker = mock_worker
    mock_worker.stop.assert_called_once()


@patch.object(ToolInstance, "__init__", return_value=None)
def test_shutdown_evicts_from_cache(mock_init: MagicMock):
    """shutdown() should remove itself from _instances."""
    inst = ToolInstance.get("esm2")
    assert "esm2" in _instances
    inst.shutdown()
    assert "esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persistent_with_instance_name(mock_init: MagicMock):
    """Custom instance_name should be used as cache key."""
    with ToolInstance.persist_tool("esm2", instance_name="my-esm2") as inst:
        assert "my-esm2" in _instances
        assert "esm2" not in _instances
        assert _instances["my-esm2"] is inst
    assert "my-esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persistent_anonymous_caches_when_slot_open(mock_init: MagicMock):
    """Single anonymous persistent should cache under toolkit."""
    with ToolInstance.persist_tool("esm2") as inst:
        assert "esm2" in _instances
        assert _instances["esm2"] is inst
        # Implicit dispatch should find it
        inst.run = MagicMock(return_value={"result": "cached"})
        result = ToolInstance.dispatch("esm2", {"op": "score"})
        assert result == {"result": "cached"}
    assert "esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persistent_anonymous_skips_cache_when_slot_taken(mock_init: MagicMock):
    """Second anonymous persistent for same tool should not cache."""
    with ToolInstance.persist_tool("esm2") as inst_a:
        assert "esm2" in _instances
        assert _instances["esm2"] is inst_a

        with ToolInstance.persist_tool("esm2") as inst_b:
            # inst_b should NOT be in the cache
            assert _instances["esm2"] is inst_a  # first one still there
            assert inst_b is not inst_a

    assert "esm2" not in _instances


@patch.object(ToolInstance, "_oneshot")
@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_tool_does_not_cache_other_tools(mock_init: MagicMock, mock_oneshot: MagicMock):
    """dispatch() for a different tool should use one-shot, not auto-cache."""
    mock_oneshot.return_value = {"result": "oneshot"}

    with ToolInstance.persist_tool("esm2"):
        assert "esm2" in _instances

        # Dispatch a *different* tool — should NOT be cached
        result = ToolInstance.dispatch("blast", {"op": "search"})
        assert result == {"result": "oneshot"}
        mock_oneshot.assert_called_once()
        assert "blast" not in _instances

        # The named tool is still the only cached one
        assert list(_instances.keys()) == ["esm2"]


# ── scope() tests ──────────────────────────────────────────────────────────


@patch.object(ToolInstance, "__init__", return_value=None)
def test_scope_isolates_cache(mock_init: MagicMock):
    """Instances created inside scope() should not leak out."""
    ToolInstance.get("esm2")
    assert "esm2" in _instances

    with ToolInstance.scope():
        assert len(_active_cache()) == 0  # clean scoped cache
        ToolInstance.get("blast")
        assert "blast" in _active_cache()

    # After scope: blast gone, esm2 still in global
    assert "blast" not in _instances
    assert "esm2" in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_scope_calls_shutdown_on_exit(mock_init: MagicMock):
    """scope() should shutdown instances created inside on exit."""
    with ToolInstance.scope():
        inst = ToolInstance.get("esm2")
        assert "esm2" in _active_cache()
        mock_worker = MagicMock()
        inst._worker = mock_worker

    mock_worker.stop.assert_called_once()
    assert "esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_scope_restores_on_exception(mock_init: MagicMock):
    """scope() should restore cache even if an exception occurs inside."""
    ToolInstance.get("esm2")

    with pytest.raises(RuntimeError, match="boom"), ToolInstance.scope():
        ToolInstance.get("blast")
        raise RuntimeError("boom")

    assert "esm2" in _instances
    assert "blast" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_scope_nestable(mock_init: MagicMock):
    """Nested scope() calls should work correctly."""
    ToolInstance.get("esm2")

    with ToolInstance.scope():
        ToolInstance.get("blast")

        with ToolInstance.scope():
            assert len(_active_cache()) == 0
            ToolInstance.get("chai1")
            assert "chai1" in _active_cache()

        # Inner scope exited: chai1 gone, blast restored
        assert "blast" in _active_cache()
        assert "chai1" not in _active_cache()

    # Outer scope exited: blast gone, esm2 still in global
    assert "esm2" in _instances
    assert "blast" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_scope_does_not_affect_other_threads(mock_init: MagicMock):
    """scope() on one thread should not affect another thread's cache."""
    barrier = threading.Barrier(2)
    other_thread_saw_global = [False]

    def other_thread():
        barrier.wait()
        # This thread is not inside any scope — should see _instances
        other_thread_saw_global[0] = _active_cache() is _instances

    ToolInstance.get("esm2")

    with ToolInstance.scope():
        t = threading.Thread(target=other_thread)
        t.start()
        barrier.wait()
        t.join()

    assert other_thread_saw_global[0]


# ── persist() tests (auto-cache everything mode) ───────────────────────────


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_cleans_up_on_exit(mock_init: MagicMock):
    """All auto-cached instances should be shut down on block exit."""
    mock_workers = []
    with ToolInstance.persist():
        with patch.object(ToolInstance, "run", return_value={"r": 1}):
            ToolInstance.dispatch("esm2", {"op": "score"})
            ToolInstance.dispatch("blast", {"op": "search"})

        cache = _active_cache()
        for inst in cache.values():
            w = MagicMock()
            inst._worker = w
            mock_workers.append(w)

    for w in mock_workers:
        w.stop.assert_called_once()
    assert len(_instances) == 0


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_cleans_up_on_exception(mock_init: MagicMock):
    """Auto-cached instances should be cleaned up even on exception."""
    with pytest.raises(RuntimeError, match="boom"), ToolInstance.persist():
        with patch.object(ToolInstance, "run", return_value={"r": 1}):
            ToolInstance.dispatch("esm2", {"op": "score"})
        raise RuntimeError("boom")
    assert len(_instances) == 0
    assert not _persist_mode.get()


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_does_not_pollute_global_cache(mock_init: MagicMock):
    """Auto-cached instances should not appear in the global cache."""
    ToolInstance.get("blast")

    with ToolInstance.persist():
        with patch.object(ToolInstance, "run", return_value={"r": 1}):
            ToolInstance.dispatch("esm2", {"op": "score"})
        assert "esm2" in _active_cache()
        assert "blast" not in _active_cache()

    assert "blast" in _instances
    assert "esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_nestable(mock_init: MagicMock):
    """Nested persist() blocks should each get their own scope."""
    with ToolInstance.persist(), patch.object(ToolInstance, "run", return_value={"r": 1}):
        ToolInstance.dispatch("esm2", {"op": "score"})

        with ToolInstance.persist():
            ToolInstance.dispatch("blast", {"op": "search"})
            assert "blast" in _active_cache()
            assert "esm2" not in _active_cache()

        assert "esm2" in _active_cache()
        assert "blast" not in _active_cache()

    assert len(_instances) == 0


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_thread_isolation(mock_init: MagicMock):
    """persist() in one thread should not affect another thread."""
    barrier = threading.Barrier(2)
    other_thread_persist = [None]

    def other_thread():
        barrier.wait()
        other_thread_persist[0] = _persist_mode.get()

    with ToolInstance.persist():
        t = threading.Thread(target=other_thread)
        t.start()
        barrier.wait()
        t.join()

    assert other_thread_persist[0] is False


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_multiple_tools(mock_init: MagicMock):
    """Multiple different tools should each get auto-cached."""
    with ToolInstance.persist():
        with patch.object(ToolInstance, "run", return_value={"r": 1}):
            ToolInstance.dispatch("esm2", {"op": "score"})
            ToolInstance.dispatch("blast", {"op": "search"})
            ToolInstance.dispatch("esm2", {"op": "score"})

        cache = _active_cache()
        assert "esm2" in cache
        assert "blast" in cache
        assert len(cache) == 2
        assert mock_init.call_count == 2


@patch.object(ToolInstance, "__init__", return_value=None)
def test_persist_with_nested_persist_tool(mock_init: MagicMock):
    """persist_tool(toolkit) inside persist() should coexist correctly.

    The persist_tool instance lives in the persist scope's cache. When
    persist_tool() exits, its instance is cleaned up, but the auto-cached
    instance from persist() survives until the outer block exits.
    """
    with ToolInstance.persist(), patch.object(ToolInstance, "run", return_value={"r": 1}):
        # Auto-cached by persist mode
        ToolInstance.dispatch("esm2", {"op": "score"})
        assert "esm2" in _active_cache()

        # Explicit persistent for a different tool
        with ToolInstance.persist_tool("blast"):
            assert "blast" in _active_cache()
            ToolInstance.dispatch("blast", {"op": "search"})

        # persist_tool() exited — blast cleaned up, esm2 still alive
        assert "blast" not in _active_cache()
        assert "esm2" in _active_cache()

        # esm2 still works via persist auto-cache
        ToolInstance.dispatch("esm2", {"op": "score"})

    # persist() exited — everything cleaned up
    assert len(_instances) == 0


# ── shutdown_instance() tests ──────────────────────────────────────────────


@patch.object(ToolInstance, "__init__", return_value=None)
def test_shutdown_instance_removes_instance(mock_init: MagicMock):
    """shutdown_instance() should remove the instance from the cache."""
    ToolInstance.get("esm2")
    assert "esm2" in _instances
    ToolInstance.shutdown_instance("esm2")
    assert "esm2" not in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_shutdown_instance_calls_shutdown(mock_init: MagicMock):
    """shutdown_instance() should call shutdown() on the evicted instance."""
    inst = ToolInstance.get("esm2")
    mock_worker = MagicMock()
    inst._worker = mock_worker
    ToolInstance.shutdown_instance("esm2")
    mock_worker.stop.assert_called_once()


@patch.object(ToolInstance, "__init__", return_value=None)
def test_shutdown_instance_leaves_others(mock_init: MagicMock):
    """Shutting down one instance should not affect others."""
    ToolInstance.get("esm2")
    ToolInstance.get("blast")
    assert len(_instances) == 2
    ToolInstance.shutdown_instance("esm2")
    assert "esm2" not in _instances
    assert "blast" in _instances


@patch.object(ToolInstance, "__init__", return_value=None)
def test_shutdown_instance_nonexistent_is_noop(mock_init: MagicMock):
    """shutdown_instance() on a missing key should not raise."""
    ToolInstance.shutdown_instance("nonexistent")  # should not raise


# ── Device restart tests ───────────────────────────────────────────────────


# ── Reload-on-change tests ─────────────────────────────────────────────────


def test_persistent_worker_restarts_on_reload_param_change():
    """Changing a tracked reload param should restart the worker."""
    inst = _make_fake_instance(device="cpu")
    inst._reload_params = {
        "model_checkpoint": "esm2_t33_650M_UR50D",
    }

    mock_worker = MagicMock()
    mock_worker.script_path = inst.script_path
    inst._worker = mock_worker

    with patch("proto_tools.utils.tool_instance.PersistentWorker") as MockPW:
        new_worker = MagicMock()
        new_worker.send.return_value = {"result": "ok"}
        MockPW.return_value = new_worker

        result = inst._run_persistent(
            {"device": "cpu", "model_checkpoint": "esm2_t36_3B_UR50D"},
            reload_on={"model_checkpoint"},
        )

    mock_worker.stop.assert_called_once()
    MockPW.assert_called_once()
    assert inst._reload_params == {
        "model_checkpoint": "esm2_t36_3B_UR50D",
    }
    assert result == {"result": "ok"}


def test_persistent_worker_no_restart_same_reload_params():
    """Same reload params should reuse existing worker."""
    inst = _make_fake_instance(device="cpu")
    inst._reload_params = {
        "model_checkpoint": "esm2_t33_650M_UR50D",
    }

    mock_worker = MagicMock()
    mock_worker.script_path = inst.script_path
    mock_worker.send.return_value = {"result": "ok"}
    inst._worker = mock_worker

    result = inst._run_persistent(
        {"device": "cpu", "model_checkpoint": "esm2_t33_650M_UR50D"},
        reload_on={"model_checkpoint"},
    )

    mock_worker.stop.assert_not_called()
    assert result == {"result": "ok"}


def test_persistent_worker_no_restart_when_reload_on_unspecified():
    """``reload_on=None`` dispatches must not disturb tracked reload state.

    Otherwise the next config-bearing dispatch sees ``{}`` vs the previously
    tracked dict, declares a config change, and restarts the worker — wiping
    any worker-local state held in the subprocess.
    """
    inst = _make_fake_instance(device="cpu")
    tracked = {"model_checkpoint": "esm2_t33_650M_UR50D"}
    inst._reload_params = dict(tracked)

    mock_worker = MagicMock()
    mock_worker.script_path = inst.script_path
    mock_worker.send.return_value = {"result": "ok"}
    inst._worker = mock_worker

    # Simulates release_kv_caches: dispatched with no config → reload_on=None.
    result = inst._run_persistent(
        {"operation": "release_kv_caches", "kv_caches": []},
        reload_on=None,
    )

    mock_worker.stop.assert_not_called()
    assert inst._reload_params == tracked, (
        "reload_on=None dispatch must leave tracked reload state untouched; "
        "otherwise the next sample call triggers a spurious worker restart."
    )
    assert result == {"result": "ok"}


def _count_spawns(calls: list[tuple[dict[str, Any], set[str] | None]], toolkit: str = "esmfold2") -> int:
    """Run ``(payload, reload_on)`` calls through one fake instance and return how many workers it spawned."""
    inst = _make_fake_instance(toolkit=toolkit, device="cpu")
    spawned: list[MagicMock] = []

    def spawn(*_args: Any, **_kwargs: Any) -> MagicMock:
        worker = MagicMock()
        worker.script_path = inst.script_path
        worker.send.return_value = {"result": "ok"}
        spawned.append(worker)
        return worker

    with patch("proto_tools.utils.tool_instance.PersistentWorker", side_effect=spawn):
        for payload, reload_on in calls:
            inst._run_persistent({"device": "cpu", **payload}, reload_on=reload_on)
    return len(spawned)


def test_shared_worker_reused_across_tools_that_declare_different_reload_fields():
    """ESMFold2 prediction and inversion share one worker; alternating them on one model must not restart it.

    Prediction declares ``model_checkpoint``; inversion also declares ``lm_dropout``. Comparing the two
    declared sets as whole dicts restarted the worker on every switch (~30 s each on an H100).
    """
    pred_fields, inv_fields = ESMFold2Config.reload_fields(), ESMFold2InversionGradientConfig.reload_fields()
    assert pred_fields is not None and inv_fields is not None
    assert pred_fields < inv_fields, "the scenario needs prediction to declare a strict subset"
    pred = ({"model_checkpoint": "esmfold2-fast", "lm_dropout": 0.0}, pred_fields)
    inv = ({"model_checkpoint": "esmfold2-fast", "lm_dropout": 0.0}, inv_fields)

    assert _count_spawns([inv, pred, inv, pred, inv]) == 1
    # A prediction-spawned worker never recorded lm_dropout, so the first inversion cannot prove the
    # model equivalent and restarts once; the inversion-spawned worker then serves both.
    assert _count_spawns([pred, inv, pred, inv, pred]) == 2


@pytest.mark.parametrize(
    "calls",
    [
        [
            ({"model_checkpoint": "esmfold2-fast", "lm_dropout": 0.0}, {"model_checkpoint", "lm_dropout"}),
            ({"model_checkpoint": "esmfold2"}, {"model_checkpoint"}),
        ],
        [
            ({"model_checkpoint": "esmfold2-fast", "lm_dropout": 0.0}, {"model_checkpoint", "lm_dropout"}),
            ({"model_checkpoint": "esmfold2-fast", "lm_dropout": 0.1}, {"model_checkpoint", "lm_dropout"}),
        ],
    ],
    ids=["checkpoint-across-tools", "dropout-same-tool"],
)
def test_shared_worker_restarts_when_a_declared_field_differs(calls: list[tuple[dict[str, Any], set[str]]]):
    """Reuse across tools is allowed only for an equivalent model: a declared field that differs restarts."""
    assert _count_spawns(calls) == 2


def test_an_opted_in_field_sent_but_not_declared_must_still_match():
    """Opting a field in excuses declaring it, not contradicting it.

    ESMFold2 prediction does not declare ``lm_dropout`` but sends the 0.0 it folds with, so a worker an
    inversion tool spawned with dropout on is replaced here rather than rebuilt inside the live process.
    Evo2 ICL is the same shape — it pins ``model_checkpoint="evo2_7b"`` and declares nothing — but Evo2
    has opted no field in, so it replaces the worker either way.
    """
    inversion_dropout_on = ({"model_checkpoint": "m", "lm_dropout": 0.3}, {"model_checkpoint", "lm_dropout"})
    inversion_default = ({"model_checkpoint": "m", "lm_dropout": 0.0}, {"model_checkpoint", "lm_dropout"})
    prediction = ({"model_checkpoint": "m", "lm_dropout": 0.0}, {"model_checkpoint"})

    assert _count_spawns([inversion_dropout_on, prediction]) == 2
    assert _count_spawns([inversion_default, prediction, inversion_default]) == 1


def test_untracked_spawn_leaves_reload_state_unknown():
    """A worker spawned by a ``reload_on=None`` dispatch records nothing, so the next tracked call restarts it."""
    untracked = ({"operation": "release_kv_caches"}, None)
    tracked = ({"model_checkpoint": "a"}, {"model_checkpoint"})
    assert _count_spawns([untracked, tracked]) == 2


def test_reload_changes_reports_unknown_and_contradicting_fields():
    """The restart log names each blocking field with its recorded and requested value."""
    changes = _reload_changes(
        {"model_checkpoint": "esmfold2-fast", "seed_model": 1},
        {"model_checkpoint": "esmfold2-fast", "lm_dropout": 0.0},
        {"model_checkpoint": "esmfold2-fast", "lm_dropout": 0.0, "seed_model": 2},
        shared_fields=frozenset({"seed_model"}),
    )
    assert changes == {"lm_dropout": ("<unset>", 0.0), "seed_model": (1, 2)}


def test_micromamba_appears_only_once_it_can_be_run(tmp_path: Path, monkeypatch):
    """A download that dies mid-extraction must leave nothing at the final path.

    ``bin/micromamba`` is the readiness signal for the unlocked fast path in ``_ensure_micromamba``:
    a process that finds it there runs it. Extracting straight to that path published the binary
    while it was still being written, and running one an extraction still holds open fails with
    ``ETXTBSY`` — which is how three test shards against a fresh PROTO_HOME lost a toolkit's whole
    env to "Text file busy". Driven through ``_ensure_micromamba`` so that extracting to the final
    directory again would fail here, not just a change to the staging helper.
    """
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    final = tmp_path / ".micromamba" / "bin" / "micromamba"

    # A SIGKILL between the staging directory and the rename skips the cleanup, so this stands in
    # for one a dead process left behind: the next bootstrap sweeps it under the lock.
    stale = tmp_path / ".micromamba" / ".staging.dead"
    (stale / "bin").mkdir(parents=True)
    (stale / "bin" / "micromamba").write_bytes(b"half a bina")

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        if cmd and cmd[0] == "curl":
            return subprocess.CompletedProcess(cmd, 0, stdout=b"archive", stderr=b"")
        # tar: write a partial binary where it was told to extract, then fail
        target = Path(cmd[cmd.index("-C") + 1]) / "bin"
        target.mkdir(parents=True, exist_ok=True)
        (target / "micromamba").write_bytes(b"half a bina")
        raise subprocess.CalledProcessError(2, cmd, stderr=b"interrupted")

    def fail_urlopen(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("no network for the fallback either")

    with (
        patch("proto_tools.utils.tool_instance.subprocess.run", side_effect=fake_run),
        patch("urllib.request.urlopen", side_effect=fail_urlopen),
        pytest.raises(RuntimeError, match="Failed to download/extract micromamba"),
    ):
        ToolInstance._ensure_micromamba()

    assert not final.exists(), "a failed extraction published a partial binary at the final path"
    assert not list((tmp_path / ".micromamba").glob(".staging.*")), "staging was left behind"
    assert not stale.exists(), "a staging directory from a killed process was never swept"


def test_micromamba_is_published_executable(tmp_path: Path):
    """A finished extraction is renamed into place, executable, leaving no staging behind."""
    mamba_root = tmp_path / ".micromamba"
    mamba_root.mkdir()
    with ToolInstance._staged_micromamba(mamba_root) as staged:
        (staged / "bin").mkdir(parents=True)
        (staged / "bin" / "micromamba").write_bytes(b"#!/bin/sh\nexit 0\n")

    published = mamba_root / "bin" / "micromamba"
    assert published.is_file() and os.access(published, os.X_OK)
    assert not list(mamba_root.glob(".staging.*"))


def test_a_transient_os_error_does_not_poison_the_toolkit(monkeypatch, tmp_path: Path):
    """A build that fails on a busy machine is retried, not remembered.

    ``_build_failures`` makes every later call in the process fail without retrying. That is right for
    a build that will fail the same way again, and wrong for ``ETXTBSY``: one such error turned into
    ten failures when a toolkit's remaining tests all raised "previously failed setup".
    """
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))  # _ensure_env writes a first-run sentinel
    inst = _make_fake_instance(toolkit="esm2")
    inst._env_ready = False  # the fake is built ready; this test needs the build path
    monkeypatch.setattr(inst, "_purge_legacy_helper_copies", lambda: None)
    monkeypatch.setattr(ToolInstance, "_build_failures", {}, raising=False)

    for error, remembered in (
        (OSError(errno.ETXTBSY, "Text file busy"), False),
        (RuntimeError("setup.sh failed: missing dependency"), True),
    ):
        ToolInstance._build_failures.clear()
        with patch.object(inst, "_create_env", side_effect=error), pytest.raises(type(error)):
            inst._ensure_env()
        assert (inst.toolkit in ToolInstance._build_failures) is remembered, (
            f"{type(error).__name__} should {'be' if remembered else 'not be'} recorded"
        )


def test_leaving_a_reload_field_undeclared_is_opt_in_per_field():
    """Only a field opted in for its toolkit may be left undeclared; every other one restarts.

    Reuse is sound only when the worker holds the model the call asks for, which this layer cannot
    see, so each field earns it individually (``_SHARED_RELOAD_FIELDS``).
    """
    wide = ({"model_checkpoint": "m", "lm_dropout": 0.0}, {"model_checkpoint", "lm_dropout"})
    narrow = ({"model_checkpoint": "m"}, {"model_checkpoint"})
    extra = (
        {"model_checkpoint": "m", "lm_dropout": 0.0, "adapter": "a"},
        {"model_checkpoint", "lm_dropout", "adapter"},
    )

    assert tool_instance._SHARED_RELOAD_FIELDS["esmfold2"] == frozenset({"lm_dropout"})
    assert _count_spawns([wide, narrow, wide]) == 1
    # A toolkit that has opted no field in replaces the worker on each switch.
    assert "esm2" not in tool_instance._SHARED_RELOAD_FIELDS
    assert _count_spawns([wide, narrow, wide], toolkit="esm2") == 3
    # An opt-in names one field, so a second undeclared field added later still restarts.
    assert _count_spawns([extra, narrow]) == 2


@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_derives_reload_on_from_config(mock_init: MagicMock):
    """dispatch() should derive reload_on from config's reload_fields()."""
    from proto_tools.utils.base_config import BaseConfig, ConfigField

    class TestConfig(BaseConfig):
        model_checkpoint: str = ConfigField(
            default="default",
            title="Model Checkpoint",
            description="model",
            reload_on_change=True,
        )

    inst = ToolInstance.get("esm2")
    inst.run = MagicMock(return_value={"result": "ok"})

    cfg = TestConfig()
    ToolInstance.dispatch(
        "esm2",
        {"op": "score", "device": "cpu"},
        config=cfg,
    )
    inst.run.assert_called_once_with(
        {"op": "score", "device": "cpu"},
        script_path=None,
        verbose=cfg.verbose,
        timeout=DEFAULT_TIMEOUT,
        reload_on={"model_checkpoint"},
    )


# ── BaseConfig.credential_fields() tests ──────────────────────────────────────


def _credential_config():
    from proto_tools.utils.base_config import BaseConfig, ConfigField

    class MyConfig(BaseConfig):
        api_key: str | None = ConfigField(title="API Key", description="Key.", credential="PROTO_TEST_KEY")
        model: str = ConfigField(default="m", title="Model", description="m")

    return MyConfig


def test_credential_field_is_flagged_in_schema_and_hidden_from_repr(monkeypatch):
    """Hosted services read the flag from the schema; repr must never print the value."""
    monkeypatch.delenv("PROTO_TEST_KEY", raising=False)
    MyConfig = _credential_config()

    assert MyConfig.credential_fields() == {"api_key"}
    assert MyConfig.cache_exclude_fields() >= {"api_key"}
    properties = MyConfig.model_json_schema()["properties"]
    assert properties["api_key"]["credential"] == "PROTO_TEST_KEY"
    assert "credential" not in properties["model"]
    assert properties["api_key"]["description"] == "Key. Falls back to $PROTO_TEST_KEY."
    assert "sk-live" not in repr(MyConfig(api_key="sk-live"))


@pytest.mark.parametrize(
    ("env", "given", "expected"),
    [
        ("from-env", "from-config", "from-config"),
        ("from-env", None, "from-env"),
        ("from-env", "", "from-env"),
        ("from-env", "   ", "from-env"),
        (None, "", None),
        ("   ", None, None),
        (None, "  padded  ", "padded"),
    ],
)
def test_credential_config_value_wins_and_blank_means_unset(monkeypatch, env, given, expected):
    MyConfig = _credential_config()
    if env is None:
        monkeypatch.delenv("PROTO_TEST_KEY", raising=False)
    else:
        monkeypatch.setenv("PROTO_TEST_KEY", env)

    assert MyConfig(api_key=given).api_key == expected
    if given is None:
        assert MyConfig().api_key == expected


def test_assigning_a_blank_credential_falls_back_to_the_env(monkeypatch):
    monkeypatch.setenv("PROTO_TEST_KEY", "from-env")
    config = _credential_config()(api_key="from-config")

    config.api_key = ""

    assert config.api_key == "from-env"


def test_credential_rejects_a_hand_written_default():
    from proto_tools.utils.base_config import ConfigField

    with pytest.raises(TypeError, match="PROTO_TEST_KEY"):
        ConfigField(default=None, title="Key", description="Key.", credential="PROTO_TEST_KEY")


# ── BaseConfig.reload_fields() tests ──────────────────────────────────────


def test_reload_fields_excludes_non_reload():
    """Fields without reload_on_change are excluded."""
    from proto_tools.utils.base_config import BaseConfig, ConfigField

    class MyConfig(BaseConfig):
        reload_me: str = ConfigField(
            default="a",
            title="Reload Me",
            description="r",
            reload_on_change=True,
        )
        leave_me: str = ConfigField(default="b", title="Leave Me", description="l")

    fields = MyConfig.reload_fields()
    assert "reload_me" in fields
    assert "leave_me" not in fields


def test_reload_fields_follow_the_backend():
    """A field marked for some backends restarts only their workers; one marked True restarts every backend's."""
    from proto_tools.utils.base_config import BaseConfig, ConfigField

    class MyConfig(BaseConfig):
        everywhere: str = ConfigField(default="a", title="Everywhere", description="e", reload_on_change=True)
        reference_only: int = ConfigField(
            default=1, title="Reference", description="r", reload_on_change=("reference",)
        )

    assert MyConfig.reload_fields() == MyConfig.reload_fields("reference") == {"everywhere", "reference_only"}
    assert MyConfig.reload_fields("colabfold") == {"everywhere"}


def test_reload_on_change_refuses_a_tuple_missing_its_comma():
    """``("reference")`` is a string, which would be stored as its letters and never match a backend."""
    from proto_tools.utils.base_config import ConfigField

    with pytest.raises(TypeError, match="trailing comma"):
        ConfigField(default=1, title="Reference", description="r", reload_on_change=("reference"))


# ── Timeout tests ──────────────────────────────────────────────────────────

# One-shot script that appends to a file in its HF cache for 5s, then writes its output.
_GROWING_DOWNLOAD_SCRIPT = """\
import json, os, pathlib, sys, time

blob = pathlib.Path(os.environ["HF_HOME"]) / "hub" / "blob.incomplete"
blob.parent.mkdir(parents=True, exist_ok=True)
end = time.monotonic() + 5
with open(blob, "ab") as f:
    while time.monotonic() < end:
        f.write(b"x" * 1024)
        f.flush()
        time.sleep(0.05)
with open(sys.argv[2], "w") as out:
    json.dump({"ok": True}, out)
"""


def test_oneshot_timeout_raises():
    """_run_oneshot() should SIGTERM/SIGKILL the process group and raise TimeoutError."""
    inst = _make_fake_instance()

    fake_proc = MagicMock()
    fake_proc.pid = 12345
    fake_proc.stderr = MagicMock()
    fake_proc.stderr.__iter__ = lambda self: iter([])  # drain thread sees EOF immediately

    def _never_exits(timeout: float | None = None) -> int:
        time.sleep(min(timeout or 0, 0.05))
        raise subprocess.TimeoutExpired(cmd="x", timeout=timeout)

    fake_proc.wait.side_effect = _never_exits

    with (
        patch("proto_tools.utils.device._cuda_inventory", return_value=None),  # keep the GPU query off the mock
        patch("proto_tools.utils.tool_instance.subprocess.Popen", return_value=fake_proc),
        patch("proto_tools.utils.tool_instance.os.killpg") as mock_killpg,
        pytest.raises(TimeoutError, match="timed out after 1s"),
    ):
        inst._run_oneshot(
            {"op": "score"},
            script_path=Path("/fake/inference.py"),
            timeout=1,
        )

    # SIGTERM first, then SIGKILL escalation when the SIGTERM wait also times out.
    sent_signals = [call.args[1] for call in mock_killpg.call_args_list]
    assert sent_signals == [signal.SIGTERM, signal.SIGKILL]
    assert all(call.args[0] == 12345 for call in mock_killpg.call_args_list)


@pytest.mark.skip_ci  # sleeps out a real stall window; the clock, not the runner, sets its duration
def test_oneshot_download_progress_is_not_charged_to_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A one-shot run that keeps growing its HF cache past ``timeout`` still completes."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PROTO_DOWNLOAD_POLL_SECONDS", "0.2")
    monkeypatch.setattr(download_progress, "_MIN_GROWTH_BYTES", 1)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    script = tmp_path / "download.py"
    script.write_text(_GROWING_DOWNLOAD_SCRIPT)
    inst = _make_fake_instance(toolkit="test_tool", _tmp_dir=venv)

    assert inst._run_oneshot({}, script_path=script, timeout=2) == {"ok": True}


@patch.object(ToolInstance, "_oneshot")
@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_reads_timeout_from_config(mock_init: MagicMock, mock_oneshot: MagicMock):
    """dispatch() should use timeout from config object."""
    from proto_tools.utils.base_config import BaseConfig

    mock_oneshot.return_value = {"result": "ok"}
    cfg = BaseConfig(timeout=60)
    ToolInstance.dispatch("esm2", {"op": "score"}, config=cfg)
    mock_oneshot.assert_called_once_with(
        "esm2",
        {"op": "score"},
        backend=REFERENCE,
        script_path=None,
        verbose=cfg.verbose,
        timeout=60,
    )


@patch.object(ToolInstance, "_oneshot")
@patch.object(ToolInstance, "__init__", return_value=None)
def test_dispatch_uses_effective_timeout_override(mock_init: MagicMock, mock_oneshot: MagicMock):
    """dispatch() should call config.effective_timeout(), letting tools relax the cap conditionally."""
    from proto_tools.utils.base_config import BaseConfig

    class _FlagConfig(BaseConfig):
        big_db: bool = False

        def effective_timeout(self) -> int | None:
            return None if self.big_db else self.timeout

    mock_oneshot.return_value = {"result": "ok"}
    ToolInstance.dispatch("esm2", {"op": "score"}, config=_FlagConfig(big_db=True, timeout=60))
    assert mock_oneshot.call_args.kwargs["timeout"] is None

    mock_oneshot.reset_mock()
    ToolInstance.dispatch("esm2", {"op": "score"}, config=_FlagConfig(big_db=False, timeout=60))
    assert mock_oneshot.call_args.kwargs["timeout"] == 60


# ── Warmup timeout tests ──────────────────────────────────────────────────


def test_seen_config_gets_normal_timeout():
    """A previously-completed config should get the normal timeout."""
    inst = _make_fake_instance(needs_warmup=True)
    params = {"model_name": "protenix_mini_esm_v0.5.0"}

    # Mark this config as completed
    inst._mark_warmup_complete(params)

    result = inst._apply_warmup_timeout(1200, params)
    assert result == 1200  # normal timeout


def test_different_configs_independent():
    """Different config combos should have independent warmup markers."""
    inst = _make_fake_instance(needs_warmup=True)
    params_a = {"model_name": "protenix_base_default_v1.0.0"}
    params_b = {"model_name": "protenix_mini_esm_v0.5.0"}

    # Mark config A as completed
    inst._mark_warmup_complete(params_a)

    # Config A should get normal timeout
    assert inst._apply_warmup_timeout(1200, params_a) == 1200
    # Config B should still get warmup timeout
    assert inst._apply_warmup_timeout(1200, params_b) == 3600


def test_empty_params_warmup():
    """Empty reload_params (no reload_on_change fields) should still track warmup."""
    inst = _make_fake_instance(needs_warmup=True)

    # First run with empty params should get warmup
    assert inst._apply_warmup_timeout(600, {}) == 3600

    # After marking complete, should get normal timeout
    inst._mark_warmup_complete({})
    assert inst._apply_warmup_timeout(600, {}) == 600


def test_warmup_timeout_is_at_least_configured():
    """Warmup timeout should be max(WARMUP, configured), not always WARMUP."""
    inst = _make_fake_instance(needs_warmup=True)
    params = {"model_name": "big_model"}

    # If configured timeout is larger than warmup, use the larger one
    result = inst._apply_warmup_timeout(5000, params)
    assert result == 5000


def test_warmup_with_none_timeout():
    """When timeout=None, the caller has opted out of any cap — even on first run."""
    inst = _make_fake_instance(needs_warmup=True)
    params = {"model_name": "some_model"}

    result = inst._apply_warmup_timeout(None, params)
    assert result is None


def test_persistent_warmup_on_config_change():
    """Switching to a new config in _run_persistent should trigger warmup timeout."""
    inst = _make_fake_instance(device="cpu")
    # Pre-mark old config as complete
    old_params = {"model_checkpoint": "esm2_t33_650M_UR50D"}
    inst._mark_warmup_complete(old_params)
    inst._reload_params = dict(old_params)

    mock_worker = MagicMock()
    mock_worker.script_path = inst.script_path
    inst._worker = mock_worker

    with patch("proto_tools.utils.tool_instance.PersistentWorker") as MockPW:
        new_worker = MagicMock()
        new_worker.send.return_value = {"result": "ok"}
        MockPW.return_value = new_worker

        inst._run_persistent(
            {"device": "cpu", "model_checkpoint": "esm2_t36_3B_UR50D"},
            timeout=600,
            reload_on={"model_checkpoint"},
        )

        # New config triggers warmup; configured 600 should be bumped to WARMUP (3600).
        call_args = new_worker.send.call_args
        assert call_args.kwargs.get("timeout") == 3600 or call_args[1].get("timeout") == 3600


# ── Thread safety tests ───────────────────────────────────────────────────


@patch.object(ToolInstance, "__init__", return_value=None)
def test_concurrent_get_returns_same_instance(mock_init: MagicMock):
    """Many threads calling get() should all receive the same instance."""
    num_threads = 10
    barrier = threading.Barrier(num_threads)
    results: list[ToolInstance] = [None] * num_threads

    def worker(idx: int):
        barrier.wait()  # all threads start together
        results[idx] = ToolInstance.get("esm2")

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(worker, i) for i in range(num_threads)]
        for f in futures:
            f.result()

    # All threads should have gotten the same object
    assert all(r is results[0] for r in results)
    assert len(_instances) == 1
    # __init__ called at most twice (double-check loser creates then discards)
    assert mock_init.call_count <= 2


@patch.object(ToolInstance, "__init__", return_value=None)
def test_concurrent_dispatch_with_cached_instance(mock_init: MagicMock):
    """Many threads dispatching to the same cached instance should succeed."""
    inst = ToolInstance.get("esm2")
    inst.run = MagicMock(return_value={"result": "ok"})

    num_threads = 10
    barrier = threading.Barrier(num_threads)
    errors: list[Exception] = []

    def worker():
        barrier.wait()
        try:
            result = ToolInstance.dispatch("esm2", {"op": "score"})
            assert result == {"result": "ok"}
        except Exception as e:
            errors.append(e)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(worker) for _ in range(num_threads)]
        for f in futures:
            f.result()

    assert errors == [], f"Dispatch errors: {errors}"
    assert inst.run.call_count == num_threads


# ── _create_env() edge case tests ─────────────────────────────────────────


def test_failure_writes_status_and_raises(tmp_path: Path):
    """_create_env() should write FAILED status and raise on setup.sh failure."""
    inst = ToolInstance.__new__(ToolInstance)
    inst.toolkit = "fake_tool"
    inst.backend = REFERENCE
    inst.qualified_name = "fake_tool"
    inst.device = "cpu"
    inst.env_path = tmp_path / "fake_env"
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\nexit 1\n")
    (tmp_path / "python_version.txt").write_text("default: 3.12\n")
    inst._tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": []}
    commands = []

    def _create_env_dir(*args, **kwargs):
        """Simulate 'python -m venv' creating the directory."""
        commands.append(args[0])
        inst.env_path.mkdir(parents=True, exist_ok=True)

    with (
        patch.object(
            inst,
            "_ensure_micromamba",
            return_value=Path("/fake/micromamba"),
        ),
        patch.object(
            inst,
            "_ensure_foundation_env",
            return_value=Path("/fake/foundation_env"),
        ),
        patch(
            "proto_tools.utils.tool_instance.subprocess.run",
            side_effect=_create_env_dir,
        ),
        patch(
            "proto_tools.utils.tool_instance._run_setup_script",
            return_value=(42, "setup failed!"),
        ),
        pytest.raises(RuntimeError, match=r"setup\.sh failed"),
    ):
        inst._create_env()

    status = (inst.env_path / "STATUS.txt").read_text()
    assert status.startswith("FAILED")
    assert "42" in status
    assert "Setup hash:" in status
    assert f"uv={UV_VERSION}" in commands[0], "every setup.sh relies on the env being created with pinned uv"


def _rebuild_case(
    tmp_path: Path, setup_returncode: int, raises: BaseException | None = None, no_passthrough: list[str] | None = None
) -> ToolInstance:
    """Rebuild a working env whose setup files changed, with setup.sh exiting ``setup_returncode`` or raising."""
    inst = ToolInstance.__new__(ToolInstance)
    inst.toolkit = "fake_tool"
    inst.backend = REFERENCE
    inst.qualified_name = "fake_tool"
    inst.device = "cpu"
    inst.env_path = tmp_path / "fake_env"
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\n")
    (tmp_path / "python_version.txt").write_text("default: 3.12\n")
    inst._tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": no_passthrough or []}
    inst.env_path.mkdir()
    (inst.env_path / "STATUS.txt").write_text("SUCCESS\nSetup hash: old\nLast failed setup hash: earlier\n")
    (inst.env_path / "marker").write_text("working env")

    def run_setup(*args, log_path: Path, **kwargs):
        inst.setup_env = kwargs["env"]
        log_path.write_text("setup output\nthe real error\n")
        if raises is not None:
            raise raises
        return setup_returncode, "setup output\nthe real error\n"

    with (
        patch.object(inst, "_is_env_ok", return_value=False),
        patch.object(inst, "_ensure_micromamba", return_value=Path("/fake/micromamba")),
        patch.object(inst, "_ensure_foundation_env", return_value=Path("/fake/foundation_env")),
        patch(
            "proto_tools.utils.tool_instance.subprocess.run",
            side_effect=lambda *a, **k: inst.env_path.mkdir(parents=True, exist_ok=True),
        ),
        patch("proto_tools.utils.tool_instance._run_setup_script", side_effect=run_setup),
    ):
        if raises is not None:
            with pytest.raises(type(raises)):
                inst._create_env()
        elif setup_returncode:
            with pytest.raises(RuntimeError, match=r"setup\.sh failed"):
                inst._create_env()
        else:
            inst._create_env()
    return inst


def test_failed_rebuild_restores_previous_env(tmp_path: Path):
    """A rebuild that fails puts the previously working env back, recording why the rebuild failed."""
    inst = _rebuild_case(tmp_path, setup_returncode=1)
    assert (inst.env_path / "marker").read_text() == "working env"
    status = (inst.env_path / "STATUS.txt").read_text()
    assert status.startswith("SUCCESS\nSetup hash: old\n")
    assert "earlier" not in status, "the newest failure replaces the record of an earlier one"
    assert f"Last failed setup hash: {inst._setup_hash()}\n" in status
    assert "Last failed error: the real error\n" in status
    assert f"Last failed log: {inst.env_path / 'failed_setup.log'}\n" in status
    assert (inst.env_path / "failed_setup.log").read_text() == "setup output\nthe real error\n"
    assert not (tmp_path / "fake_env.previous").exists()


def test_setup_script_shares_protos_micromamba_cache(tmp_path: Path, monkeypatch):
    """setup.sh's own micromamba calls use proto's root, never the user's default one."""
    monkeypatch.setenv("MAMBA_ROOT_PREFIX", str(tmp_path / "users_own_root"))
    inst = _rebuild_case(tmp_path, setup_returncode=0)
    assert inst.setup_env["MAMBA_ROOT_PREFIX"] == str(ToolInstance._get_micromamba_root())


def test_setup_script_keeps_the_parent_library_path_a_toolkit_blocks_at_runtime(tmp_path: Path, monkeypatch):
    """setup.sh runs host tools such as git, whose libraries may come only from the parent's LD_LIBRARY_PATH."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/modules/curl/lib")
    inst = _rebuild_case(tmp_path, setup_returncode=0, no_passthrough=["LD_LIBRARY_PATH"])
    assert "/modules/curl/lib" in inst.setup_env["LD_LIBRARY_PATH"].split(":")


@pytest.mark.parametrize("raises", [KeyboardInterrupt(), OSError(errno.ETXTBSY, "Text file busy")])
def test_interrupted_or_transient_rebuild_restores_without_recording(tmp_path: Path, raises: BaseException):
    """An interrupt or a busy-file error restores the env but is not recorded as a failure of these setup files."""
    inst = _rebuild_case(tmp_path, setup_returncode=1, raises=raises)
    assert (inst.env_path / "marker").read_text() == "working env"
    assert (inst.env_path / "STATUS.txt").read_text() == "SUCCESS\nSetup hash: old\nLast failed setup hash: earlier\n"
    assert not (inst.env_path / "failed_setup.log").exists()


def _rename_unless_restoring(src: Path, dst: Path) -> Path:
    """Rename as usual, except refuse to move ``*.previous`` back, as a leftover file in the target would."""
    if src.name.endswith(".previous"):
        raise OSError(errno.ENOTEMPTY, "Directory not empty")
    os.rename(src, dst)
    return Path(dst)


def test_failed_restore_raises_the_build_error(tmp_path: Path):
    """When the working env cannot be moved back, the build's error is raised and the env is kept aside."""
    with patch.object(Path, "rename", autospec=True, side_effect=_rename_unless_restoring):
        _rebuild_case(tmp_path, setup_returncode=1)
    assert (tmp_path / "fake_env.previous" / "marker").read_text() == "working env"


def test_successful_rebuild_discards_previous_env(tmp_path: Path):
    """After a rebuild succeeds, the moved-aside env is deleted and the new env is in place."""
    inst = _rebuild_case(tmp_path, setup_returncode=0)
    assert not (inst.env_path / "marker").exists()
    status = (inst.env_path / "STATUS.txt").read_text()
    assert "Setup hash: old" not in status
    assert "Last failed" not in status
    assert not (tmp_path / "fake_env.previous").exists()


def test_called_process_detail_decodes_stderr_then_stdout():
    """Captured bytes are decoded; stderr wins, stdout is the fallback."""
    e_stderr = subprocess.CalledProcessError(1, "x", stderr=b"boom on stderr\n")
    assert ToolInstance._called_process_detail(e_stderr) == "boom on stderr"

    e_stdout = subprocess.CalledProcessError(1, "x", output=b"boom on stdout", stderr=b"")
    assert ToolInstance._called_process_detail(e_stdout) == "boom on stdout"

    e_empty = subprocess.CalledProcessError(1, "x", stderr=b"", output=b"")
    assert ToolInstance._called_process_detail(e_empty) == ""

    # Whitespace-only stderr is blank after tailing, so stdout is still used.
    e_blank_stderr = subprocess.CalledProcessError(1, "x", stderr=b"\n  \n", output=b"real stdout error")
    assert ToolInstance._called_process_detail(e_blank_stderr) == "real stdout error"


def test_fix_env_hint_points_to_fix_env_skill():
    """Build-failure guidance names the skill, the eject flow, and to iterate."""
    hint = _make_fake_instance(toolkit="esm2")._fix_env_hint()
    assert "fix-env" in hint
    assert "proto-tools eject-standalone esm2" in hint
    assert "PROTO_ESM2_STANDALONE_DIR" in hint
    assert "PROTO_ENV_VERBOSE" in hint
    assert "editable" in hint.lower()
    assert "iterat" in hint.lower()


def test_micromamba_create_failure_surfaces_detail_and_hint(tmp_path: Path):
    """A failed `micromamba create` raises with captured stderr + fix-env guidance.

    Regression: the create call used check=True/capture_output=True with no
    except, so the CalledProcessError surfaced only "returned non-zero exit
    status N" and the captured stderr was dropped.
    """
    inst = ToolInstance.__new__(ToolInstance)
    inst.toolkit = "esm2"
    inst.backend = REFERENCE
    inst.qualified_name = "esm2"
    inst.device = "cpu"
    inst.env_path = tmp_path / "fake_env"  # absent -> skip rmtree branch
    inst.setup_script = tmp_path / "setup.sh"
    inst._tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": []}

    err = subprocess.CalledProcessError(
        returncode=1, cmd=["micromamba", "create"], stderr=b"PackagesNotFoundError: libfoo"
    )
    with (
        patch.object(inst, "_ensure_micromamba", return_value=Path("/fake/mm/bin/micromamba")),
        patch.object(inst, "_get_python_version", return_value="3.12"),
        patch("proto_tools.utils.tool_instance.subprocess.run", side_effect=err),
        pytest.raises(RuntimeError) as excinfo,
    ):
        inst._create_env()

    msg = str(excinfo.value)
    assert "micromamba create failed" in msg
    assert "PackagesNotFoundError: libfoo" in msg  # captured stderr, not swallowed
    assert "eject-standalone esm2" in msg
    assert "PROTO_ESM2_STANDALONE_DIR" in msg
    assert ToolInstance._build_failures["esm2"] == "PackagesNotFoundError: libfoo"


def test_build_failure_prevents_retry_in_process(tmp_path: Path):
    """After _create_env fails, _ensure_env raises immediately on retry."""
    inst = _make_fake_instance()
    inst._env_ready = False
    inst.env_path = tmp_path / "fake_env"
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\nexit 1\n")

    with (
        patch.object(ToolInstance, "_is_env_ok", return_value=False),
        patch.object(
            ToolInstance,
            "_create_env",
            side_effect=RuntimeError("'fake_tool' may not be compatible with your system. setup.sh failed (exit 1)."),
        ) as mock_create,
    ):
        with pytest.raises(RuntimeError, match=r"setup\.sh failed"):
            inst._ensure_env()

        mock_create.assert_called_once()

        # Second call should fail fast without calling _create_env again
        with pytest.raises(RuntimeError, match="may not be compatible"):
            inst._ensure_env()

        assert mock_create.call_count == 1


def test_stale_failure_warns_and_retries(tmp_path: Path, caplog):
    """A FAILED STATUS.txt with matching hash logs a warning and retries."""
    inst = _make_fake_instance()
    inst._env_ready = False
    inst.env_path = tmp_path / "fake_env"
    inst.env_path.mkdir()
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\necho hi\n")

    setup_hash = inst._setup_hash()
    status_file = inst.env_path / "STATUS.txt"
    status_file.write_text(
        f"FAILED\n\n"
        f"Return code: 1\n"
        f"Command: {inst.setup_script}\n"
        f"Setup hash: {setup_hash}\n"
        f"Timestamp: 2025-01-01\n\n"
        f"OUTPUT:\nInstalling dependencies...\npip install exploded\n"
    )

    with (
        patch.object(ToolInstance, "_is_env_ok", return_value=False),
        patch.object(ToolInstance, "_create_env") as mock_create,
        caplog.at_level(logging.WARNING),
    ):
        inst._ensure_env()

    mock_create.assert_called_once()
    assert "previously failed to build" in caplog.text
    assert f"(hash={setup_hash}): pip install exploded." in caplog.text


def test_changed_setup_hash_logs_info_and_retries(tmp_path: Path, caplog):
    """A FAILED STATUS.txt with a different hash logs info and retries."""
    inst = _make_fake_instance()
    inst._env_ready = False
    inst.env_path = tmp_path / "fake_env"
    inst.env_path.mkdir()
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\necho fixed\n")

    status_file = inst.env_path / "STATUS.txt"
    status_file.write_text(
        "FAILED\n\n"
        "Return code: 1\n"
        "Command: setup.sh\n"
        "Setup hash: 0000000000000000\n"
        "Timestamp: 2025-01-01\n\n"
        "OUTPUT:\n\n"
    )

    with (
        patch.object(ToolInstance, "_is_env_ok", return_value=False),
        patch.object(ToolInstance, "_create_env") as mock_create,
        caplog.at_level(logging.INFO),
    ):
        inst._ensure_env()

    mock_create.assert_called_once()
    assert "Setup files changed" in caplog.text


def test_purged_weights_rebuild_the_env(tmp_path: Path, monkeypatch, caplog):
    """A built env whose weights were deleted since (e.g. by a scratch purge) is set up again, saying why."""
    from proto_tools.utils.weights_manifest import RECORD_NAME, write_manifest

    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path / "cache"))
    weights = tmp_path / "cache" / "esm2" / "weights" / "model.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"w")
    inst = _make_fake_instance()
    inst._env_ready = False
    inst.env_path = tmp_path / "fake_env"
    (inst.env_path / "bin").mkdir(parents=True)
    (inst.env_path / RECORD_NAME).write_text(f"esm2\t{weights.parent}\n")
    (inst.env_path / "bin" / "python").symlink_to(sys.executable)
    (inst.env_path / "STATUS.txt").write_text("SUCCESS\nSetup hash: abc\n")
    write_manifest(inst.env_path, "esm2")

    with patch.object(ToolInstance, "_setup_hash", return_value="abc"):
        assert inst._is_env_ok()
        weights.unlink()
        assert not inst._is_env_ok()
        with patch.object(ToolInstance, "_create_env") as mock_create, caplog.at_level(logging.INFO):
            inst._ensure_env()

    mock_create.assert_called_once()
    assert "Setting up esm2 again to download its weights: 1 weight file(s) are missing" in caplog.text


@pytest.mark.parametrize(
    ("failed_record", "expected"),
    [
        (False, "Setup files changed"),
        (True, "previously failed to rebuild with the same setup files"),
    ],
)
def test_success_status_with_stale_hash_rebuilds(tmp_path: Path, caplog, failed_record, expected):
    """A SUCCESS STATUS.txt with a stale hash rebuilds, warning when these setup files already failed to."""
    inst = _make_fake_instance()
    inst._env_ready = False
    inst.env_path = tmp_path / "fake_env"
    inst.env_path.mkdir()
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\necho updated\n")

    status = "SUCCESS\nSetup hash: 0000000000000000\n"
    if failed_record:
        status += f"Last failed setup hash: {inst._setup_hash()}\nLast failed error: boom\nLast failed log: /x.log\n"
    (inst.env_path / "STATUS.txt").write_text(status)

    with patch.object(ToolInstance, "_create_env") as mock_create, caplog.at_level(logging.INFO):
        inst._ensure_env()

    mock_create.assert_called_once()
    assert expected in caplog.text


# ── Setup hash tests ──────────────────────────────────────────────────────


_SETUP_FILES = ("setup.sh", "requirements.txt", "env_vars.txt", "release.json")


def _setup_folder(tmp_path: Path) -> ToolInstance:
    inst = ToolInstance.__new__(ToolInstance)
    inst.setup_script = tmp_path / "setup.sh"
    for name in _SETUP_FILES:
        (tmp_path / name).write_text("v1\n")
    return inst


@pytest.mark.parametrize("filename", _SETUP_FILES)
def test_hash_changes_when_setup_file_changes(tmp_path: Path, filename: str):
    """Editing any file beside setup.sh changes the setup hash, one setup.sh reads on its own included."""
    inst = _setup_folder(tmp_path)
    hash_v1 = inst._setup_hash()

    (tmp_path / filename).write_text("v2\n")

    assert inst._setup_hash() != hash_v1


def test_hash_changes_when_a_setup_file_is_renamed(tmp_path: Path):
    """The hash covers each file's name, so the same bytes under another name are a different setup."""
    inst = _setup_folder(tmp_path)
    hash_v1 = inst._setup_hash()

    (tmp_path / "release.json").rename(tmp_path / "pins.json")

    assert inst._setup_hash() != hash_v1


@pytest.mark.parametrize("filename", ["inference.py", "platforms.yaml", ".DS_Store", "src/model.py"])
def test_hash_ignores_what_setup_does_not_install(tmp_path: Path, filename: str):
    """Worker code runs from source, and platforms.yaml and dotfiles are not setup inputs: none rebuilds the env."""
    inst = _setup_folder(tmp_path)
    hash_v1 = inst._setup_hash()

    (tmp_path / filename).parent.mkdir(exist_ok=True)
    (tmp_path / filename).write_text("new\n")

    assert inst._setup_hash() == hash_v1


# ── _is_env_ok() tests ───────────────────────────────────────────────────


def test_returns_false_when_hash_mismatches(tmp_path: Path):
    """_is_env_ok() should return False when setup files changed."""
    inst = ToolInstance.__new__(ToolInstance)
    inst.env_path = tmp_path / "fake_env"
    inst.env_path.mkdir()
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\necho updated\n")

    status_file = inst.env_path / "STATUS.txt"
    status_file.write_text("SUCCESS\nSetup hash: 0000000000000000\n")

    # Create a fake python executable that succeeds
    bin_dir = inst.env_path / "bin"
    bin_dir.mkdir()
    python_exe = bin_dir / "python"
    python_exe.write_text("#!/bin/bash\necho 'Python 3.12'\n")
    python_exe.chmod(0o755)

    with patch(
        "proto_tools.utils.tool_instance.subprocess.run",
        return_value=MagicMock(returncode=0),
    ):
        assert inst._is_env_ok() is False


def test_returns_true_when_hash_matches(tmp_path: Path, monkeypatch):
    """_is_env_ok() should return True when hash matches, python works, and the weights are recorded."""
    from proto_tools.utils.weights_manifest import write_manifest

    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path / "cache"))
    inst = ToolInstance.__new__(ToolInstance)
    inst.env_path = tmp_path / "fake_env"
    inst.env_path.mkdir()
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\necho hi\n")

    current_hash = inst._setup_hash()
    status_file = inst.env_path / "STATUS.txt"
    status_file.write_text(f"SUCCESS\nSetup hash: {current_hash}\n")
    write_manifest(inst.env_path, "esm2")

    bin_dir = inst.env_path / "bin"
    bin_dir.mkdir()
    python_exe = bin_dir / "python"
    python_exe.write_text("#!/bin/bash\necho 'Python 3.12'\n")
    python_exe.chmod(0o755)

    with patch(
        "proto_tools.utils.tool_instance.subprocess.run",
        return_value=MagicMock(returncode=0),
    ):
        assert inst._is_env_ok() is True


def _built_env(tmp_path: Path, monkeypatch, *, platform_line: str = "", torch_build: str = "") -> ToolInstance:
    """An env that passes every other ``_is_env_ok`` check, recorded with ``platform_line``."""
    from proto_tools.utils.weights_manifest import write_manifest

    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path / "cache"))
    inst = ToolInstance.__new__(ToolInstance)
    inst.env_path = tmp_path / "fake_env"
    (inst.env_path / "bin").mkdir(parents=True)
    (inst.env_path / "bin" / "python").write_text("")
    inst.setup_script = tmp_path / "setup.sh"
    inst.setup_script.write_text("#!/bin/bash\necho hi\n")
    (inst.env_path / "STATUS.txt").write_text(f"SUCCESS\nSetup hash: {inst._setup_hash()}\n{platform_line}")
    write_manifest(inst.env_path, "esm2")
    if torch_build:
        (inst.env_path / f"lib/python3.12/site-packages/torch-2.5.1{torch_build}.dist-info").mkdir(parents=True)
    return inst


@pytest.mark.parametrize(
    ("built", "now", "ok"),
    [
        ({"platform_line": "Compute platform: cpu\n"}, "cuda", False),
        ({"platform_line": "Compute platform: cpu\n"}, "cpu", True),
        ({"platform_line": "Compute platform: cuda\n"}, "cpu", True),
        ({"platform_line": "Compute platform: cuda\n"}, "cuda", True),
        # Envs built before the platform was recorded: judged by the torch they hold
        ({"torch_build": "+cpu"}, "cuda", False),
        ({"torch_build": "+cpu"}, "cpu", True),
        ({"torch_build": "+cu126"}, "cuda", True),
        ({}, "cuda", True),
    ],
)
def test_an_env_built_without_a_gpu_is_rebuilt_once_one_is_visible(tmp_path: Path, monkeypatch, built, now, ok):
    """A CPU-only build is rebuilt where a GPU is visible; a GPU build is kept everywhere."""
    inst = _built_env(tmp_path, monkeypatch, **built)
    monkeypatch.setattr(
        "proto_tools.utils.compute_deps.detect_compute_environment", lambda: {"DETECTED_COMPUTE_PLATFORM": now}
    )

    with patch("proto_tools.utils.tool_instance.subprocess.run", return_value=MagicMock(returncode=0)):
        assert inst._is_env_ok() is ok


def test_rebuilding_a_cpu_build_for_the_gpu_says_why_once(tmp_path: Path, monkeypatch, caplog):
    """The rebuild reports its reason exactly once, though the check runs at several steps."""
    built = _built_env(tmp_path, monkeypatch, platform_line="Compute platform: cpu\n")
    inst = _make_fake_instance(_tmp_dir=tmp_path)
    inst.env_path, inst.setup_script, inst._env_ready = built.env_path, built.setup_script, False
    monkeypatch.setattr(
        "proto_tools.utils.compute_deps.detect_compute_environment", lambda: {"DETECTED_COMPUTE_PLATFORM": "cuda"}
    )

    with (
        patch("proto_tools.utils.tool_instance.subprocess.run", return_value=MagicMock(returncode=0)),
        patch.object(ToolInstance, "_ensure_micromamba", side_effect=RuntimeError("stop after the removal")),
        caplog.at_level(logging.INFO, logger="proto_tools.utils.tool_instance"),
        pytest.raises(RuntimeError, match="stop after the removal"),
    ):
        inst._ensure_env()

    assert [r.getMessage() for r in caplog.records].count(
        f"Rebuilding {inst.toolkit} for the GPU: it was built where no GPU was visible, so it has CPU-only packages"
    ) == 1
    assert (inst.env_path / "STATUS.txt").read_text().startswith("SUCCESS")  # the failed rebuild restored the CPU env


def _cuda_host(driver: str) -> dict[str, str]:
    """What detect_compute_environment reports on a CUDA host with this driver major."""
    return {"DETECTED_COMPUTE_PLATFORM": "cuda", "DETECTED_DRIVER_VERSION": driver}


_CU130_BUILD = "Compute platform: cuda\nDriver: 580\nTorch CUDA build: cu130\nJAX CUDA build: cuda13\n"
_CU128_BUILD = "Compute platform: cuda\nDriver: 570\nTorch CUDA build: cu128\nJAX CUDA build: cuda12\n"


@pytest.mark.parametrize(
    ("built", "now", "ok"),
    [
        (_CU130_BUILD, _cuda_host("570"), False),
        (
            "Compute platform: cuda\nDriver: 580\nTorch CUDA build: cu126\nJAX CUDA build: cuda13\n",
            _cuda_host("570"),
            False,
        ),  # torch runs here, JAX cuda13 does not
        (_CU130_BUILD, _cuda_host("580"), True),
        (_CU130_BUILD, _cuda_host("0"), True),  # driver unknown
        (_CU130_BUILD, {"DETECTED_COMPUTE_PLATFORM": "cpu"}, True),
        ("Compute platform: cuda\n", _cuda_host("535"), True),  # built before the build was recorded
        (
            "Compute platform: cuda\nDriver: 580\nTorch index: cu130\n",
            _cuda_host("570"),
            True,
        ),  # recommended, not installed
    ],
)
def test_an_env_built_for_a_newer_driver_is_rebuilt_only_where_it_cannot_run(
    tmp_path: Path, monkeypatch, built, now, ok
):
    """Only an older driver than the build's, too old for its CUDA build, makes the env stale."""
    inst = _built_env(tmp_path, monkeypatch, platform_line=built)
    monkeypatch.setattr("proto_tools.utils.compute_deps.detect_compute_environment", lambda: now)

    with patch("proto_tools.utils.tool_instance.subprocess.run", return_value=MagicMock(returncode=0)):
        assert inst._is_env_ok() is ok


def test_a_raised_driver_minimum_never_rebuilds_an_env_on_its_own_build_driver(tmp_path: Path, monkeypatch):
    """A proto-tools update that raises a build's minimum driver leaves envs on the driver they were built on."""
    inst = _built_env(tmp_path, monkeypatch, platform_line=_CU128_BUILD)
    monkeypatch.setattr("proto_tools.utils.compute_deps.detect_compute_environment", lambda: _cuda_host("570"))
    monkeypatch.setattr("proto_tools.utils.compute_deps.min_driver_for", lambda _build: 575)

    with patch("proto_tools.utils.tool_instance.subprocess.run", return_value=MagicMock(returncode=0)):
        assert inst._is_env_ok() is True


def test_a_cuda_build_records_the_cuda_builds_it_installed(tmp_path: Path):
    """STATUS.txt records the torch and JAX CUDA builds in the env, not the ones the host recommended."""
    from proto_tools.utils.tool_instance import _build_status_lines

    site = tmp_path / "lib" / "python3.12" / "site-packages"
    (site / "torch").mkdir(parents=True)
    (site / "torch" / "version.py").write_text("__version__ = '2.7.1+cu126'\ncuda: Optional[str] = '12.6'\n")
    (site / "jax_cuda13_plugin-0.7.0.dist-info").mkdir()
    env = {
        "DETECTED_COMPUTE_PLATFORM": "cuda",
        "DETECTED_DRIVER_VERSION": "580",
        "RECOMMENDED_TORCH_INDEX": "https://download.pytorch.org/whl/cu130",
        "RECOMMENDED_JAX_VARIANT": "cuda12",
    }
    assert _build_status_lines(env, tmp_path) == (
        "Compute platform: cuda\nDriver: 580\nTorch CUDA build: cu126\nJAX CUDA build: cuda13\n"
    )

    (site / "torch" / "version.py").write_text("__version__ = '2.7.1+cpu'\ncuda: Optional[str] = None\n")
    (site / "jax_cuda13_plugin-0.7.0.dist-info").rmdir()
    assert _build_status_lines(env, tmp_path) == "Compute platform: cuda\nDriver: 580\n"
    assert _build_status_lines({"DETECTED_COMPUTE_PLATFORM": "cpu"}, tmp_path) == "Compute platform: cpu\n"


# ── _run_oneshot() output tests ──────────────────────────────────────────


def test_run_oneshot_reads_output(tmp_path: Path):
    """_run_oneshot() should return the parsed output JSON."""
    script = tmp_path / "echo_script.py"
    script.write_text(
        textwrap.dedent("""\
        import json, sys
        input_path, output_path = sys.argv[1], sys.argv[2]
        with open(input_path) as f:
            data = json.load(f)
        result = {"echo": data}
        with open(output_path, "w") as f:
            json.dump(result, f)
    """)
    )

    inst = ToolInstance.__new__(ToolInstance)
    inst.toolkit = "test"
    inst.backend = REFERENCE
    inst.qualified_name = "test"
    inst.device = "cpu"
    # Use current Python as the "venv" python
    python_dir = Path(sys.executable).parent
    inst.env_path = python_dir.parent
    inst.script_path = script
    inst._tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": []}
    inst._env_ready = True

    result = inst._run_oneshot(
        {"hello": "world"},
        script_path=script,
    )
    assert result == {"echo": {"hello": "world"}}


def _make_oneshot_instance(toolkit: str, script: Path) -> ToolInstance:
    """Build a real-execution ToolInstance pointed at the current Python."""
    inst = ToolInstance.__new__(ToolInstance)
    inst.toolkit = toolkit
    inst.backend = REFERENCE
    inst.qualified_name = toolkit
    inst.device = "cpu"
    inst.env_path = Path(sys.executable).parent.parent
    inst.script_path = script
    inst._tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": []}
    inst._env_ready = True
    return inst


def test_run_oneshot_demuxes_tagged_log_lines(tmp_path: Path):
    """One-shot must demux subprocess worker.* log records onto the parent's namespace.

    Regression lock: at verbose < 2 a naive ``subprocess.run`` path would silently
    drop tagged JSON lines. The Popen + drain thread refactor delivers them live
    to ``proto_tools.worker.{toolkit}.*``.

    ``from standalone_helpers import get_logger`` resolves off the ``PYTHONPATH``
    published by ``_build_subprocess_env``; the package init then triggers ``install()``.
    """
    standalone_dir = tmp_path / "standalone"
    standalone_dir.mkdir()
    script = standalone_dir / "tagged_emitter.py"
    script.write_text(
        textwrap.dedent("""\
        import json, sys
        from standalone_helpers import get_logger

        logger = get_logger("demo")

        def main():
            input_path, output_path = sys.argv[1], sys.argv[2]
            with open(input_path) as f:
                data = json.load(f)
            logger.info(data["msg"], update_status=True)
            with open(output_path, "w") as f:
                json.dump({"ok": True}, f)
        if __name__ == "__main__":
            main()
        """)
    )

    captured: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record)

    parent = logging.getLogger("proto_tools.worker.oneshot_test")
    parent.addHandler(_Capture())
    parent.setLevel(logging.DEBUG)

    inst = _make_oneshot_instance("oneshot_test", script)
    sentinel = "ONESHOT_TAGGED_xyz"
    try:
        # verbose=1 so the toolkit logger admits INFO records (level=0 sets WARNING).
        result = inst._run_oneshot({"msg": sentinel}, script_path=script, verbose=1)
    finally:
        parent.handlers = [h for h in parent.handlers if not isinstance(h, _Capture)]

    assert result == {"ok": True}
    matches = [r for r in captured if sentinel in r.getMessage()]
    assert matches, f"sentinel not re-emitted; captured names={[r.name for r in captured]}"
    record = matches[0]
    assert record.name.startswith("proto_tools.worker.oneshot_test")
    assert getattr(record, "update_status", False) is True


def test_run_oneshot_buffers_raw_lines_for_crash_context(tmp_path: Path):
    """On non-zero exit, raw stderr lines must surface via CalledProcessError.stderr."""
    script = tmp_path / "raw_failer.py"
    script.write_text(
        textwrap.dedent("""\
        import sys
        sys.stderr.write("CRASH_CONTEXT_SENTINEL_xyz\\n")
        sys.stderr.flush()
        sys.exit(7)
        """)
    )
    inst = _make_oneshot_instance("test_fail", script)

    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        inst._run_oneshot({}, script_path=script)

    assert excinfo.value.returncode == 7
    assert "CRASH_CONTEXT_SENTINEL_xyz" in (excinfo.value.stderr or "")


def test_run_oneshot_level_3_tees_raw_stderr_to_parent(tmp_path: Path, capfd):
    """At verbose=3, untagged subprocess stderr must be teed to the parent's stderr."""
    script = tmp_path / "raw_emitter.py"
    script.write_text(
        textwrap.dedent("""\
        import json, sys
        def main():
            input_path, output_path = sys.argv[1], sys.argv[2]
            sys.stderr.write("LEVEL3_RAW_TEE_xyz\\n")
            sys.stderr.flush()
            with open(output_path, "w") as f:
                json.dump({"ok": True}, f)
        if __name__ == "__main__":
            main()
        """)
    )
    inst = _make_oneshot_instance("test_tee", script)

    result = inst._run_oneshot({}, script_path=script, verbose=3)
    assert result == {"ok": True}

    captured = capfd.readouterr()
    assert "LEVEL3_RAW_TEE_xyz" in captured.err


def test_run_oneshot_level_2_does_not_tee_raw_stderr(tmp_path: Path, capfd, monkeypatch):
    """At verbose=2 (debug), untagged subprocess stderr is hidden; only level 3 tees.

    Clears ``PROTO_WORKER_VERBOSE`` because the session-scoped
    ``_force_verbose_tools`` fixture sets it to 3 for debugging visibility,
    which would otherwise force ``effective_verbose = max(2, 3) = 3``.
    """
    monkeypatch.delenv("PROTO_WORKER_VERBOSE", raising=False)
    script = tmp_path / "raw_emitter_v2.py"
    script.write_text(
        textwrap.dedent("""\
        import json, sys
        def main():
            input_path, output_path = sys.argv[1], sys.argv[2]
            sys.stderr.write("LEVEL2_NO_TEE_xyz\\n")
            sys.stderr.flush()
            with open(output_path, "w") as f:
                json.dump({"ok": True}, f)
        if __name__ == "__main__":
            main()
        """)
    )
    inst = _make_oneshot_instance("test_no_tee", script)

    result = inst._run_oneshot({}, script_path=script, verbose=2)
    assert result == {"ok": True}

    captured = capfd.readouterr()
    assert "LEVEL2_NO_TEE_xyz" not in captured.err


# ── env_vars.txt loading tests ─────────────────────────────────────────────


def test_init_loads_env_vars():
    """ToolInstance should parse env_vars.txt from the standalone dir."""
    inst = ToolInstance("alphagenome")
    # alphagenome has an env_vars.txt with [set] LD_LIBRARY_PATH
    assert any("LD_LIBRARY_PATH" in entry for entry in inst._tool_env_vars["set"])


def test_init_empty_env_vars_for_tool_without_file():
    """Tools without env_vars.txt should get empty lists."""
    inst = ToolInstance("tmalign")
    assert inst._tool_env_vars == {"passthrough": [], "set": [], "no_passthrough": []}


# ── _run_setup_script (PROTO_ENV_VERBOSE / PROTO_ENV_LOG_DIR) ──────────────


def _make_setup_script(tmp_path: Path, body: str) -> Path:
    """Write a minimal setup.sh-compatible bash script at tmp_path/setup.sh."""
    script = tmp_path / "setup.sh"
    script.write_text(f"#!/bin/bash\n{body}\n")
    script.chmod(0o755)
    return script


def test_run_setup_script_writes_log_and_returns_output(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTO_ENV_VERBOSE", raising=False)
    monkeypatch.delenv("PROTO_ENV_LOG_DIR", raising=False)
    script = _make_setup_script(tmp_path, 'echo "hello from setup"; echo "stderr line" >&2')
    log_path = tmp_path / "setup.log"

    rc, combined = _run_setup_script(
        script,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        log_path=log_path,
        toolkit="fake",
    )

    assert rc == 0
    assert "hello from setup" in combined
    assert "stderr line" in combined  # stderr merged into stdout via stderr=STDOUT
    assert log_path.exists()
    assert log_path.read_text() == combined


def test_run_setup_script_verbose_mirrors_to_stderr(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("PROTO_ENV_VERBOSE", "1")
    monkeypatch.delenv("PROTO_ENV_LOG_DIR", raising=False)
    script = _make_setup_script(tmp_path, 'echo "VERBOSE_MARKER_42"')
    log_path = tmp_path / "setup.log"

    rc, _ = _run_setup_script(
        script,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        log_path=log_path,
        toolkit="fake",
    )

    assert rc == 0
    captured = capfd.readouterr()
    assert "VERBOSE_MARKER_42" in captured.err


def test_run_setup_script_quiet_by_default(tmp_path, monkeypatch, capfd):
    monkeypatch.delenv("PROTO_ENV_VERBOSE", raising=False)
    monkeypatch.delenv("PROTO_ENV_LOG_DIR", raising=False)
    script = _make_setup_script(tmp_path, 'echo "SHOULD_NOT_APPEAR_IN_STDERR"')
    log_path = tmp_path / "setup.log"

    _run_setup_script(
        script,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        log_path=log_path,
        toolkit="fake",
    )

    captured = capfd.readouterr()
    assert "SHOULD_NOT_APPEAR_IN_STDERR" not in captured.err


def test_run_setup_script_mirrors_log_to_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTO_ENV_VERBOSE", raising=False)
    mirror = tmp_path / "mirror"
    monkeypatch.setenv("PROTO_ENV_LOG_DIR", str(mirror))
    script = _make_setup_script(tmp_path, 'echo "MIRROR_MARKER_99"')
    log_path = tmp_path / "setup.log"

    _run_setup_script(
        script,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        log_path=log_path,
        toolkit="fake",
    )

    mirrored = mirror / "fake_setup.log"
    assert mirrored.exists()
    assert "MIRROR_MARKER_99" in mirrored.read_text()


def test_run_setup_script_swallows_mirror_oserror(tmp_path, monkeypatch):
    """A broken PROTO_ENV_LOG_DIR (e.g. a warmup volume unmounted at runtime) must not fail the env build."""
    monkeypatch.delenv("PROTO_ENV_VERBOSE", raising=False)
    broken_symlink = tmp_path / "weights"
    broken_symlink.symlink_to(tmp_path / "does_not_exist")
    monkeypatch.setenv("PROTO_ENV_LOG_DIR", str(broken_symlink / "_deploy_logs"))
    script = _make_setup_script(tmp_path, 'echo "ok"')

    rc, combined = _run_setup_script(
        script,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        log_path=tmp_path / "setup.log",
        toolkit="fake",
    )

    assert rc == 0
    assert "ok" in combined


def test_run_setup_script_propagates_nonzero_exit(tmp_path, monkeypatch):
    monkeypatch.delenv("PROTO_ENV_VERBOSE", raising=False)
    monkeypatch.delenv("PROTO_ENV_LOG_DIR", raising=False)
    script = _make_setup_script(tmp_path, 'echo "before fail"; exit 7')
    log_path = tmp_path / "setup.log"

    rc, combined = _run_setup_script(
        script,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        log_path=log_path,
        toolkit="fake",
    )

    assert rc == 7
    assert "before fail" in combined
    assert "before fail" in log_path.read_text()


# ── Tool discovery: _has_valid_standalone / _get_tool_dirs / cleanup ──────


def _make_standalone(root: Path, category: str, tool: str, files: list[str]) -> Path:
    """Create a tool directory with given files inside standalone/."""
    standalone = root / category / tool / "standalone"
    standalone.mkdir(parents=True)
    for name in files:
        (standalone / name).touch()
    return root / category / tool


@pytest.mark.parametrize("filename", ["setup.sh", "inference.py", "run.py"])
def test_has_valid_standalone_accepts_required_files(tmp_path: Path, filename: str) -> None:
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    (standalone / filename).touch()
    assert ToolInstance._has_valid_standalone(standalone)


@pytest.mark.parametrize(
    "files",
    [[], ["standalone_helpers.sh"], ["standalone_helpers.sh", "standalone_helpers.py"]],
    ids=["empty", "helpers-sh-only", "helpers-both"],
)
def test_has_valid_standalone_rejects_invalid(tmp_path: Path, files: list[str]) -> None:
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    for f in files:
        (standalone / f).touch()
    assert not ToolInstance._has_valid_standalone(standalone)


def test_cleanup_removes_stale_and_preserves_valid(tmp_path: Path) -> None:
    stale = _make_standalone(tmp_path, "old_cat", "mytool", ["standalone_helpers.sh", "standalone_helpers.py"])
    valid = _make_standalone(tmp_path, "new_cat", "mytool", ["setup.sh", "run.py"])

    ToolInstance._cleanup_stale_standalone_dirs(tools_dir=tmp_path)

    assert not stale.exists()
    assert valid.exists()
    assert (valid / "standalone" / "setup.sh").exists()


def test_cleanup_ignores_dirs_with_unknown_files(tmp_path: Path) -> None:
    tool = _make_standalone(tmp_path, "cat", "mytool", ["standalone_helpers.sh", "unknown.txt"])

    ToolInstance._cleanup_stale_standalone_dirs(tools_dir=tmp_path)

    assert tool.exists()


def _instance_with_script_dir(script_dir: Path) -> ToolInstance:
    """A bare ToolInstance whose script lives in ``script_dir``, for purge tests."""
    inst = ToolInstance.__new__(ToolInstance)
    inst.script_path = script_dir / "run.py"
    ToolInstance._purged_helper_dirs.discard(script_dir)
    return inst


def test_purge_removes_legacy_helper_copies(tmp_path: Path) -> None:
    """Copies written by older versions are removed; real tool files are untouched."""
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    (standalone / "run.py").touch()
    (standalone / "setup.sh").touch()
    (standalone / "standalone_helpers.sh").touch()
    (standalone / "standalone_helpers.py").touch()
    helpers_pkg = standalone / "standalone_helpers"
    helpers_pkg.mkdir()
    (helpers_pkg / "__init__.py").touch()

    _instance_with_script_dir(standalone)._purge_legacy_helper_copies()

    assert not helpers_pkg.exists()
    assert not (standalone / "standalone_helpers.sh").exists()
    assert not (standalone / "standalone_helpers.py").exists()
    assert (standalone / "run.py").exists()
    assert (standalone / "setup.sh").exists()


def test_purge_is_what_keeps_a_stale_copy_off_sys_path_zero(tmp_path: Path) -> None:
    """Why the purge exists: one-shot execs the script directly, so its dir is sys.path[0].

    ``_run_oneshot`` builds ``[env/bin/python, <script>, ...]`` with no bootstrap, so nothing
    can re-order ``sys.path`` from outside and a sibling ``standalone_helpers/`` wins over the
    published one. Removing it is the only lever.
    """
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    (standalone / "run.py").write_text("import standalone_helpers\n")
    stale = standalone / "standalone_helpers"
    stale.mkdir()
    (stale / "__init__.py").write_text("raise RuntimeError('stale copy imported')\n")

    proc = subprocess.run(
        [sys.executable, str(standalone / "run.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "stale copy imported" in proc.stderr, "expected the sibling copy to win before purging"

    _instance_with_script_dir(standalone)._purge_legacy_helper_copies()

    proc = subprocess.run(
        [sys.executable, str(standalone / "run.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "stale copy imported" not in proc.stderr


def test_purge_warns_instead_of_raising_on_read_only_tree(tmp_path: Path, caplog) -> None:
    """A read-only install can't be cleaned, but that must not break the run."""
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    (standalone / "run.py").touch()
    (standalone / "standalone_helpers.py").touch()
    standalone.chmod(0o555)

    try:
        with caplog.at_level(logging.WARNING):
            _instance_with_script_dir(standalone)._purge_legacy_helper_copies()
    finally:
        standalone.chmod(0o755)

    assert "standalone_helpers.py" in caplog.text


def test_purge_runs_once_per_directory(tmp_path: Path) -> None:
    """The purge is cheap on the hot path: a directory is only scanned once per process."""
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    (standalone / "run.py").touch()

    inst = _instance_with_script_dir(standalone)
    inst._purge_legacy_helper_copies()
    (standalone / "standalone_helpers.py").touch()
    inst._purge_legacy_helper_copies()

    assert (standalone / "standalone_helpers.py").exists()


# ── Foundation env autodetect ───────────────────────────────────────────────


def _fake_which(present: dict[str, str | None]):
    """Return a shutil.which replacement that consults ``present``."""

    def _which(name: str) -> str | None:
        return present.get(name)

    return _which


def _fake_compiler_version(major: int):
    """Return a subprocess.run replacement that fakes ``gcc/g++ --version`` output."""

    def _run(cmd, *args, **kwargs):
        bin_path = cmd[0]
        name = Path(bin_path).name
        result = MagicMock()
        result.returncode = 0
        result.stdout = f"{name} (Ubuntu {major}.4.0-1ubuntu1~22.04) {major}.4.0\n"
        result.stderr = ""
        return result

    return _run


def _all_foundation_tools_present() -> dict[str, str]:
    """All foundation binaries present (helper for host-probe tests)."""
    return {
        "git": "/usr/bin/git",
        "curl": "/usr/bin/curl",
        "make": "/usr/bin/make",
        "cmake": "/usr/bin/cmake",
        "pkg-config": "/usr/bin/pkg-config",
        "ar": "/usr/bin/ar",
        "gcc": "/usr/bin/gcc",
        "g++": "/usr/bin/g++",
    }


def test_host_probe_skips_when_modern_tools_present(monkeypatch):
    """All required binaries present + gcc/g++ >= MIN_FOUNDATION_GCC → host satisfies contract."""
    from proto_tools.utils.foundation_env import MIN_FOUNDATION_GCC, host_has_foundation_tools

    monkeypatch.delenv("PROTO_USE_FOUNDATION_ENV", raising=False)
    present = _all_foundation_tools_present()
    with (
        patch("proto_tools.utils.foundation_env.shutil.which", side_effect=_fake_which(present)),
        patch("subprocess.run", side_effect=_fake_compiler_version(MIN_FOUNDATION_GCC)),
    ):
        assert host_has_foundation_tools() is True
        assert ToolInstance._ensure_foundation_env() is None


def test_host_probe_falls_through_when_gcc_too_old(monkeypatch, tmp_path):
    """Gcc below MIN_FOUNDATION_GCC → probe returns False; _ensure_foundation_env attempts install."""
    from proto_tools.utils.foundation_env import MIN_FOUNDATION_GCC, host_has_foundation_tools

    monkeypatch.delenv("PROTO_USE_FOUNDATION_ENV", raising=False)
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))

    present = _all_foundation_tools_present()
    install_called = False
    foundation_path = ToolInstance._get_foundation_env_path()
    fake_compiler = _fake_compiler_version(MIN_FOUNDATION_GCC - 1)

    # foundation_env.subprocess and tool_instance.subprocess refer to the same
    # module — one patch covers both. Dispatch by command shape: --version
    # probes hit the compiler fake; mamba create hits the install fake.
    def _fake_run(cmd, *args, **kwargs):
        nonlocal install_called
        if "create" in cmd:
            install_called = True
            foundation_path.mkdir(parents=True, exist_ok=True)
            result = MagicMock()
            result.returncode = 0
            return result
        return fake_compiler(cmd, *args, **kwargs)

    with (
        patch("proto_tools.utils.foundation_env.shutil.which", side_effect=_fake_which(present)),
        patch("subprocess.run", side_effect=_fake_run),
        patch.object(ToolInstance, "_ensure_micromamba", return_value=Path("/fake/mamba")),
    ):
        assert host_has_foundation_tools() is False
        result = ToolInstance._ensure_foundation_env()

    assert install_called, "expected mamba create to be invoked when host gcc too old"
    assert result == foundation_path


@pytest.mark.parametrize("missing_tool", ["git", "curl", "make", "cmake", "pkg-config", "ar", "gcc", "g++"])
def test_host_probe_falls_through_when_binary_missing(monkeypatch, missing_tool):
    """Any one missing binary → probe returns False, so the foundation env is used."""
    from proto_tools.utils.foundation_env import MIN_FOUNDATION_GCC, host_has_foundation_tools

    monkeypatch.delenv("PROTO_USE_FOUNDATION_ENV", raising=False)
    present = {**_all_foundation_tools_present(), missing_tool: None}
    with (
        patch("proto_tools.utils.foundation_env.shutil.which", side_effect=_fake_which(present)),
        patch("subprocess.run", side_effect=_fake_compiler_version(MIN_FOUNDATION_GCC)),
    ):
        assert host_has_foundation_tools() is False


def test_use_env_var_zero_force_skips_without_probing(monkeypatch):
    """PROTO_USE_FOUNDATION_ENV=0 → return None without consulting the host."""
    monkeypatch.setenv("PROTO_USE_FOUNDATION_ENV", "0")
    with patch("proto_tools.utils.foundation_env.shutil.which") as mock_which:
        assert ToolInstance._ensure_foundation_env() is None
        mock_which.assert_not_called()


def test_use_env_var_one_forces_install_even_when_host_modern(monkeypatch, tmp_path):
    """PROTO_USE_FOUNDATION_ENV=1 → bypass autodetect and create the env."""
    monkeypatch.setenv("PROTO_USE_FOUNDATION_ENV", "1")
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))

    install_called = False
    foundation_path = ToolInstance._get_foundation_env_path()

    def _fake_create(cmd, *args, **kwargs):
        nonlocal install_called
        install_called = True
        foundation_path.mkdir(parents=True, exist_ok=True)
        result = MagicMock()
        result.returncode = 0
        return result

    with (
        patch("subprocess.run", side_effect=_fake_create),
        patch.object(ToolInstance, "_ensure_micromamba", return_value=Path("/fake/mamba")),
    ):
        result = ToolInstance._ensure_foundation_env()

    assert install_called, "PROTO_USE_FOUNDATION_ENV=1 should force install"
    assert result == foundation_path


def _ready_foundation_env(tmp_path, monkeypatch, tools):
    """Build a fake ready foundation env under tmp_path whose bin/ holds ``tools``."""
    monkeypatch.setenv("PROTO_USE_FOUNDATION_ENV", "1")
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    foundation_path = ToolInstance._get_foundation_env_path()
    (foundation_path / "bin").mkdir(parents=True)
    for tool in tools:
        (foundation_path / "bin" / tool).touch()
    (foundation_path / ".ready").touch()
    return foundation_path


def test_ready_foundation_env_missing_ar_installs_binutils(monkeypatch, tmp_path):
    """A ready env built before ar joined the contract gets binutils installed, not recreated."""
    foundation_path = _ready_foundation_env(tmp_path, monkeypatch, ["git", "curl", "make", "cmake", "pkg-config"])
    commands = []

    def _fake_run(cmd, *args, **kwargs):
        commands.append(cmd)
        return MagicMock(returncode=0)

    with (
        patch("subprocess.run", side_effect=_fake_run),
        patch.object(ToolInstance, "_ensure_micromamba", return_value=Path("/fake/mamba")),
    ):
        result = ToolInstance._ensure_foundation_env()

    assert result == foundation_path
    assert len(commands) == 1
    assert commands[0][:5] == ["/fake/mamba", "install", "-y", "-p", str(foundation_path)]
    assert "binutils" in commands[0]


def test_ready_foundation_env_with_every_tool_runs_nothing(monkeypatch, tmp_path):
    """A ready env that already has every foundation tool is returned without calling micromamba."""
    from proto_tools.utils.foundation_env import FOUNDATION_TOOLS

    foundation_path = _ready_foundation_env(tmp_path, monkeypatch, FOUNDATION_TOOLS)
    with patch("subprocess.run") as mock_run:
        assert ToolInstance._ensure_foundation_env() == foundation_path
        mock_run.assert_not_called()


@pytest.mark.parametrize(
    ("built", "override", "host_has_tools", "uses_foundation"),
    [
        (False, None, False, False),  # not built yet: nothing to put on PATH
        (True, None, False, True),  # built because the host lacks tools
        (True, None, True, False),  # host satisfies the contract itself
        (True, "1", True, True),  # forced on
        (True, "0", False, False),  # forced off
    ],
)
def test_active_foundation_bin_matches_foundation_env_decision(
    monkeypatch, tmp_path, built, override, host_has_tools, uses_foundation
):
    """Tool subprocesses get the foundation env's bin/ exactly when setup would use the env."""
    from proto_tools.utils import foundation_env

    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    if override is None:
        monkeypatch.delenv("PROTO_USE_FOUNDATION_ENV", raising=False)
    else:
        monkeypatch.setenv("PROTO_USE_FOUNDATION_ENV", override)
    root = foundation_env.foundation_env_path()
    if built:
        root.mkdir(parents=True)
        (root / ".ready").touch()
    with patch.object(foundation_env, "_host_has_foundation_tools_cached", return_value=host_has_tools):
        result = foundation_env.active_foundation_bin()
    assert result == (root / "bin" if uses_foundation else None)


# ── Tool-env path guard (conda binary-relocation safety) ─────────────────────


def test_get_tool_envs_root_under_proto_home(monkeypatch, tmp_path):
    """Tool envs stay strictly coupled to PROTO_HOME when PROTO_TOOL_ENVS does not move them."""
    monkeypatch.delenv("PROTO_TOOL_ENVS", raising=False)
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    assert ToolInstance._get_tool_envs_root() == tmp_path / "proto_tool_envs"


def test_get_tool_envs_root_raises_when_proto_home_too_deep(monkeypatch):
    """A PROTO_HOME too long for conda binary relocation fails fast (no silent corruption)."""
    monkeypatch.delenv("PROTO_TOOL_ENVS", raising=False)
    monkeypatch.setenv("PROTO_HOME", "/" + "d" * 250 + "/.proto")
    with pytest.raises(RuntimeError, match="Set PROTO_HOME to a shorter path"):
        ToolInstance._get_tool_envs_root()


def test_tool_envs_override_splits_envs_and_locks_while_caches_stay_shared(monkeypatch, tmp_path):
    """Why PROTO_TOOL_ENVS exists: two workers on one PROTO_HOME stop building over each other."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path / "home"))
    locks = {}
    for worker in ("worker-1", "worker-2"):
        monkeypatch.setenv("PROTO_TOOL_ENVS", str(tmp_path / worker))
        instance = ToolInstance("mock_cpu_tool")
        assert instance.env_path.parent == tmp_path / worker
        with instance._env_build_process_lock():
            locks[worker] = sorted(instance.env_path.parent.glob(".*.build.lock"))
        # The caches each worker would otherwise duplicate stay in the one shared place.
        assert ToolInstance._get_micromamba_root() == tmp_path / "home" / ".micromamba"

    assert locks["worker-1"] and locks["worker-2"], locks
    assert locks["worker-1"] != locks["worker-2"], "both workers took the same build lock"


def test_tool_envs_override_rejects_a_relative_path(monkeypatch):
    """A worker's cwd differs from its parent's, so a relative root would name two directories."""
    monkeypatch.setenv("PROTO_TOOL_ENVS", "relative/envs")
    with pytest.raises(ValueError, match="PROTO_TOOL_ENVS must be an absolute path"):
        ToolInstance._get_tool_envs_root()


def test_tool_envs_override_too_deep_blames_itself_not_proto_home(monkeypatch, tmp_path):
    """The remedy has to name the variable actually in force, or it sends the user to the wrong one."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    monkeypatch.setenv("PROTO_TOOL_ENVS", "/" + "d" * 250 + "/envs")
    with pytest.raises(RuntimeError, match="Set PROTO_TOOL_ENVS to a shorter path"):
        ToolInstance._get_tool_envs_root()


# ── Conda registry hygiene (micromamba registers envs with no way to opt out) ──


@pytest.fixture
def conda_registry(monkeypatch, tmp_path):
    """Point HOME at a scratch dir and return the conda registry path inside it."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    registry = tmp_path / "home" / ".conda" / "environments.txt"
    registry.parent.mkdir(parents=True)
    return registry


def test_only_the_env_just_built_is_deregistered(conda_registry, tmp_path):
    """Nothing this build did not create is at stake, so every other registration survives."""
    built = tmp_path / "proto" / "proto_tool_envs" / "esm2_env"
    mine = tmp_path / "miniforge" / "envs" / "research"
    another_agent = tmp_path / "other_home" / "proto_tool_envs" / "esm2_env"
    an_earlier_build = tmp_path / "proto" / "proto_tool_envs" / "mafft_env"
    conda_registry.write_text(
        f"# a comment\n{mine}\n\n{built}\n{built / 'cuda_env'}\n{another_agent}\n{an_earlier_build}\n"
    )

    ToolInstance._deregister_micromamba_envs(built)

    kept = f"# a comment\n{mine}\n\n{another_agent}\n{an_earlier_build}\n"
    assert conda_registry.read_text() == kept


def test_a_broken_registry_does_not_mask_the_build_failure(monkeypatch, tmp_path):
    """The prune runs in a finally beside a failing build, so it must not replace that error."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    registry = tmp_path / "home" / ".conda" / "environments.txt"
    registry.parent.mkdir(parents=True)
    registry.write_text(f"{tmp_path / 'env'}\n")
    real_read_text = Path.read_text

    def unreadable_registry(self, *args, **kwargs):
        if self == registry:
            raise PermissionError(13, "Operation not permitted")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable_registry)

    def fake_run(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, b"", b"create failed")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        ToolInstance._micromamba_create(Path("/bin/true"), tmp_path / "env", ["python=3.12"], {})


def test_a_build_elsewhere_leaves_the_real_registry_alone(conda_registry, monkeypatch, tmp_path):
    """A test that redirects only env_path must not reach the registrations under the real root."""
    theirs = tmp_path / "their_home" / "proto_tool_envs" / "ccd_lookup_env"
    conda_registry.write_text(f"{theirs}\n")

    monkeypatch.setenv("PROTO_HOME", str(tmp_path / "their_home"))
    monkeypatch.delenv("PROTO_TOOL_ENVS", raising=False)
    instance = ToolInstance("mock_cpu_tool")
    instance.env_path = tmp_path / "scratch" / "fake_env"
    instance.env_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ToolInstance, "_ensure_micromamba", lambda self: Path("/bin/true"))
    monkeypatch.setattr(ToolInstance, "_micromamba_create", staticmethod(lambda *args, **kwargs: None))
    monkeypatch.setattr(ToolInstance, "_ensure_foundation_env", lambda self: None)
    monkeypatch.setattr(tool_instance, "_run_setup_script", lambda *args, **kwargs: (0, ""))
    instance._build_env()

    assert conda_registry.read_text() == f"{theirs}\n"


def test_a_symlinked_registry_stays_a_symlink(conda_registry, monkeypatch, tmp_path):
    """Some setups point ~/.conda/environments.txt elsewhere; pruning must not replace the link."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path / "proto"))
    monkeypatch.delenv("PROTO_TOOL_ENVS", raising=False)
    mine = tmp_path / "miniforge" / "envs" / "research"
    target = tmp_path / "dotfiles" / "environments.txt"
    target.parent.mkdir(parents=True)
    target.write_text(f"{mine}\n{tmp_path / 'proto' / 'proto_tool_envs' / 'esm2_env'}\n")
    conda_registry.symlink_to(target)

    ToolInstance._deregister_micromamba_envs(tmp_path / "proto" / "proto_tool_envs" / "esm2_env")

    assert conda_registry.is_symlink(), "the rewrite replaced the symlink with a regular file"
    assert target.read_text() == f"{mine}\n"


def test_envs_the_setup_script_creates_are_deregistered_too(conda_registry, monkeypatch, tmp_path):
    """setup.sh builds nested envs of its own with MAMBA_BIN, and micromamba registers those too."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path / "proto"))
    monkeypatch.delenv("PROTO_TOOL_ENVS", raising=False)
    mine = tmp_path / "miniforge" / "envs" / "research"
    conda_registry.write_text(f"{mine}\n")

    instance = ToolInstance("mock_cpu_tool")
    instance.env_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ToolInstance, "_ensure_micromamba", lambda self: Path("/bin/true"))
    monkeypatch.setattr(ToolInstance, "_micromamba_create", staticmethod(lambda *args, **kwargs: None))
    monkeypatch.setattr(ToolInstance, "_ensure_foundation_env", lambda self: None)
    nested = instance.env_path / "conda_deps"

    def fake_setup(*args, **kwargs):
        # What `"$MAMBA_BIN" create -p "$VENV_PATH/conda_deps"` leaves behind.
        with conda_registry.open("a") as handle:
            handle.write(f"{nested}\n")
        return 0, ""

    monkeypatch.setattr(tool_instance, "_run_setup_script", fake_setup)
    instance._build_env()

    assert conda_registry.read_text() == f"{mine}\n"


def test_a_failed_create_is_still_deregistered(conda_registry, monkeypatch, tmp_path):
    """A create that dies partway has already registered its prefix, so it needs removing too."""
    mine = tmp_path / "miniforge" / "envs" / "research"
    conda_registry.write_text(f"{mine}\n")
    prefix = tmp_path / "proto" / "proto_tool_envs" / "half_built_env"

    def fake_run(cmd, *args, **kwargs):
        # micromamba registers the prefix before it fails, exactly as a real partial create does.
        with conda_registry.open("a") as handle:
            handle.write(f"{prefix}\n")
        raise subprocess.CalledProcessError(1, cmd, b"", b"create failed")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        ToolInstance._micromamba_create(Path("/bin/true"), prefix, ["python=3.12"], {})

    assert conda_registry.read_text() == f"{mine}\n"


# ── Standalone env override (PROTO_<TOOLKIT>_STANDALONE_DIR + eject-standalone) ──

_OVERRIDE_TOOLKIT = "mock_cpu_tool"
_OVERRIDE_ENV_VAR = "PROTO_MOCK_CPU_TOOL_STANDALONE_DIR"


def _write_valid_standalone(dir_: Path) -> Path:
    """Create a minimal valid standalone override dir and return it."""
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "setup.sh").write_text("#!/bin/bash\necho override\n")
    (dir_ / "python_version.txt").write_text("default: 3.12\n")
    return dir_


def test_standalone_override_resolves_to_user_dir(tmp_path, monkeypatch):
    override = _write_valid_standalone(tmp_path / "custom")
    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(override))
    env_def_dir, env_name = ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)
    assert env_def_dir == override.resolve()
    # Isolated env name so the override never clobbers the packaged env.
    assert env_name.startswith(f"{_OVERRIDE_TOOLKIT}__override_")
    assert env_name != _OVERRIDE_TOOLKIT


def test_standalone_override_env_name_is_stable_and_path_specific(tmp_path, monkeypatch):
    a = _write_valid_standalone(tmp_path / "a")
    b = _write_valid_standalone(tmp_path / "b")

    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(a))
    _, name_a1 = ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)
    _, name_a2 = ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)
    assert name_a1 == name_a2  # same path -> stable env (reused, not rebuilt)

    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(b))
    _, name_b = ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)
    assert name_b != name_a1  # different path -> different env (no collision)


def test_standalone_override_missing_dir_fails_descriptively(monkeypatch):
    monkeypatch.setenv(_OVERRIDE_ENV_VAR, "/no/such/standalone/dir")
    with pytest.raises(ValueError, match="no directory exists there"):
        ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)


def test_standalone_override_missing_files_fails_descriptively(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(empty))
    with pytest.raises(ValueError, match="must contain"):
        ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)


def test_no_override_uses_packaged_standalone(monkeypatch):
    monkeypatch.delenv(_OVERRIDE_ENV_VAR, raising=False)
    env_def_dir, env_name = ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)
    assert env_name == _OVERRIDE_TOOLKIT
    assert (env_def_dir / "setup.sh").is_file()


def test_eject_standalone_copies_packaged_files(tmp_path):
    dest = ToolInstance.eject_standalone(_OVERRIDE_TOOLKIT, tmp_path)
    assert dest == (tmp_path / _OVERRIDE_TOOLKIT).resolve()
    assert (dest / "setup.sh").is_file()
    assert (dest / "python_version.txt").is_file()


def test_eject_then_override_round_trip(tmp_path, monkeypatch):
    dest = ToolInstance.eject_standalone(_OVERRIDE_TOOLKIT, tmp_path)
    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(dest))
    env_def_dir, _ = ToolInstance._resolve_env_def(_OVERRIDE_TOOLKIT)
    assert env_def_dir == dest


def test_ejected_env_keeps_the_toolkits_verified_platforms(tmp_path):
    """A shared env def holds no platforms.yaml, so ejecting a toolkit that uses one copies the toolkit's own."""
    packaged = ToolInstance._find_tool_dir("esmc") / "standalone" / "platforms.yaml"
    dest = ToolInstance.eject_standalone("esmc", tmp_path)
    assert (dest / "platforms.yaml").read_text() == packaged.read_text()


def test_eject_standalone_refuses_existing_dest(tmp_path):
    ToolInstance.eject_standalone(_OVERRIDE_TOOLKIT, tmp_path)
    with pytest.raises(FileExistsError):
        ToolInstance.eject_standalone(_OVERRIDE_TOOLKIT, tmp_path)


def test_eject_standalone_excludes_tool_implementation(tmp_path):
    """The override redirects the env definition only, so implementation must not be ejected."""
    src, _ = ToolInstance._packaged_env_def(_OVERRIDE_TOOLKIT)
    assert (src / "inference.py").is_file(), "fixture assumes the packaged dir ships a script"

    dest = ToolInstance.eject_standalone(_OVERRIDE_TOOLKIT, tmp_path)

    assert not (dest / "inference.py").exists()
    assert not (dest / "run.py").exists()
    assert (dest / "setup.sh").is_file()


def test_eject_standalone_keeps_non_python_env_definition(tmp_path):
    """Non-Python env-def files, such as a filter JSON, stay editable."""
    src, _ = ToolInstance._packaged_env_def(_OVERRIDE_TOOLKIT)
    (src_extra := src / "extra_env_asset.json").write_text("{}\n")
    try:
        dest = ToolInstance.eject_standalone(_OVERRIDE_TOOLKIT, tmp_path)
    finally:
        src_extra.unlink()
    assert (dest / "extra_env_asset.json").is_file()


def test_eject_standalone_keeps_binary_config(tmp_path):
    """binary_config.py is env config, not implementation, and fix-env documents it as editable."""
    assert "binary_config.py" in ToolInstance._EJECTABLE_PY
    assert ToolInstance._eject_ignore("", ["binary_config.py", "run.py", "setup.sh"]) == {"run.py"}


def test_override_warns_when_dir_carries_a_stale_script(tmp_path, monkeypatch, caplog):
    """Dirs ejected before implementation was excluded still have run.py; say it is ignored."""
    override = _write_valid_standalone(tmp_path / "custom")
    (override / "run.py").write_text("# left over from an older eject\n")
    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(override))

    with caplog.at_level(logging.WARNING):
        ToolInstance._standalone_override_dir(_OVERRIDE_TOOLKIT)

    assert "run.py" in caplog.text
    assert "will NOT use" in caplog.text


def test_env_path_too_long_fails_fast(tmp_path, monkeypatch):
    """The full env prefix is guarded, not just the root.

    A long env name (e.g. an override) must fail fast against conda's relocation
    limit rather than silently corrupt binaries.
    """
    monkeypatch.setenv("PROTO_HOME", str(tmp_path / ".proto"))
    monkeypatch.setattr("proto_tools.utils.tool_instance.MAX_ENV_PREFIX_LEN", 10)
    with pytest.raises(RuntimeError, match="binary-relocation limit"):
        ToolInstance(_OVERRIDE_TOOLKIT)


def _install_non_editable(venv_dir: Path) -> str:
    """``pip install`` this checkout (non-editable) into a fresh venv and return its python."""
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)], check=True, capture_output=True
    )
    python = str(venv_dir / "bin" / "python")
    install = subprocess.run(
        [python, "-m", "pip", "install", "--no-deps", "-q", str(repo_root)], capture_output=True, text=True, check=False
    )
    assert install.returncode == 0, f"install failed:\n{install.stderr[-2000:]}"
    return python


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["non-editable", "cloned"])
def test_eject_standalone_works_across_install_modes(tmp_path, mode):
    """eject-standalone must work however proto-tools is obtained.

    Covers ``pip install`` (non-editable) and running straight from a git clone on
    PYTHONPATH with no install at all. Each mode is set up in isolation and the CLI
    is run against it. For a non-editable install the standalone data files reach
    the package via package-data; for a checkout they are the source files on disk.
    An editable install reads the same source files as a checkout, so it is not
    covered separately.
    """
    import os
    import shutil

    repo_root = Path(__file__).resolve().parents[2]
    workdir = tmp_path / "cwd"  # run outside the repo so cwd never supplies the package
    workdir.mkdir()
    eject_into = tmp_path / "ejected"

    # Hermetic subprocess env: drop PYTHONPATH (so the install under test isn't
    # shadowed) and any PROTO_* config leaking from the test runner.
    base_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("PROTO_")}

    if mode == "cloned":
        clone = tmp_path / "clone"
        shutil.copytree(repo_root / "proto_tools", clone / "proto_tools")
        python = sys.executable
        env = {**base_env, "PYTHONPATH": str(clone)}
    else:
        python = _install_non_editable(tmp_path / "venv")
        env = base_env

    result = subprocess.run(
        [python, "-m", "proto_tools", "eject-standalone", "mock_cpu_tool", "--dir", str(eject_into)],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"{mode}: eject failed:\n{result.stderr[-2000:]}"
    assert (eject_into / "mock_cpu_tool" / "setup.sh").is_file()
    assert (eject_into / "mock_cpu_tool" / "python_version.txt").is_file()


_INSTALLED_PATHS_SCRIPT = """
import json

import proto_tools
from proto_tools.utils.persistent_worker import _build_subprocess_env
from proto_tools.utils.proto_home import get_proto_home
from proto_tools.utils.standalone_helpers_source.standalone_helpers import resolve_weights_dir
from proto_tools.utils.tool_instance import ToolInstance

print(json.dumps({
    "package": proto_tools.__file__,
    "proto_home": str(get_proto_home()),
    "tool_envs": str(ToolInstance._get_tool_envs_root()),
    "micromamba": str(ToolInstance._get_micromamba_root()),
    "hf_home": _build_subprocess_env(device="cpu").get("HF_HOME"),
    "toolkit_hf_home": _build_subprocess_env(device="cpu", toolkit="test_tool").get("HF_HOME"),
    "weights": resolve_weights_dir("test_tool"),
}))
"""


@pytest.mark.slow
@pytest.mark.parametrize("has_model_cache", [False, True], ids=["default-cache", "custom-cache"])
def test_non_editable_install_resolves_proto_home_paths(tmp_path, has_model_cache):
    """A ``pip install``ed proto-tools resolves every storage path from PROTO_HOME and PROTO_MODEL_CACHE.

    Runs from outside the repo so the package loads from site-packages, where anything derived
    from ``__file__`` would point into the install rather than the source tree.
    """
    import json
    import os

    python = _install_non_editable(tmp_path / "venv")
    proto_home = tmp_path / "home"
    model_cache = tmp_path / "cache"
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("PROTO_")}
    env["PROTO_HOME"] = str(proto_home)
    if has_model_cache:
        env["PROTO_MODEL_CACHE"] = str(model_cache)

    result = subprocess.run(
        [python, "-c", _INSTALLED_PATHS_SCRIPT], cwd=workdir, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    paths = json.loads(result.stdout.strip().splitlines()[-1])

    cache_root = model_cache if has_model_cache else proto_home / "proto_model_cache"
    assert "site-packages" in paths["package"], paths["package"]
    assert paths["proto_home"] == str(proto_home)
    assert paths["tool_envs"] == str(proto_home / "proto_tool_envs")
    assert paths["micromamba"] == str(proto_home / ".micromamba")
    assert paths["hf_home"] == str(cache_root / "huggingface")
    assert paths["toolkit_hf_home"] == str(cache_root / "test_tool" / "huggingface")
    assert paths["weights"] == str(cache_root / "test_tool" / "weights")


# ── Concurrent env-build serialization ───────────────────────────────────────


def test_concurrent_builds_for_same_env_are_serialized():
    """_ensure_env must not run _create_env in parallel for one env.

    Two toolkits sharing one physical env (same env_name) hitting setup at
    once must serialize on the build lock; overlapping micromamba extractions
    corrupt the env. Reproduces the shared-env race the env_name-keyed lock fixes.
    """
    active = 0
    max_active = 0
    counter_lock = threading.Lock()
    start = threading.Barrier(2)

    def fake_create_env(self):
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with counter_lock:
            active -= 1

    # Distinct toolkits, one shared env_name -> one physical env on disk.
    instances = []
    for toolkit in ("tool_a", "tool_b"):
        inst = _make_fake_instance(toolkit=toolkit)
        inst._env_ready = False
        inst.env_name = "shared_env"
        instances.append(inst)

    def worker(inst: ToolInstance):
        start.wait()
        inst._ensure_env()

    with (
        patch.object(ToolInstance, "_create_env", fake_create_env),
        patch.object(ToolInstance, "_is_env_ok", return_value=False),
        patch("proto_tools.utils.proto_home.show_first_run_notice"),
    ):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in [pool.submit(worker, inst) for inst in instances]:
                future.result()

    assert max_active == 1, f"_create_env ran concurrently (max_active={max_active})"


def test_env_build_waits_for_another_process_and_reuses_its_env(tmp_path: Path, caplog):
    """A process that finds another mid-build waits for it, then reuses the env instead of rebuilding.

    The other process holds the real lock file while it "builds" (writes STATUS.txt). Without the
    cross-process lock, _ensure_env would see no env yet and call _create_env.
    """
    inst = _make_fake_instance(_tmp_dir=tmp_path / "shared_env")
    inst._env_ready = False
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                f"""
                import time
                from pathlib import Path
                from filelock import FileLock

                with FileLock({str(tmp_path / ".shared_env.build.lock")!r}):
                    print("locked", flush=True)
                    time.sleep(0.5)
                    env = Path({str(inst.env_path)!r})
                    env.mkdir()
                    (env / "STATUS.txt").write_text("SUCCESS")
                """
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "locked"

    with (
        patch.object(inst, "_is_env_ok", side_effect=(inst.env_path / "STATUS.txt").exists),
        patch.object(inst, "_create_env") as mock_create,
        patch("proto_tools.utils.proto_home.show_first_run_notice"),
        caplog.at_level(logging.INFO, logger="proto_tools.utils.tool_instance"),
    ):
        inst._ensure_env()

    assert holder.wait(timeout=10) == 0
    mock_create.assert_not_called()
    assert inst._env_ready is True
    assert "Another process is building the esm2 environment" in caplog.text


# ── Micromamba config ───────────────────────────────────────────────────────


@pytest.mark.parametrize(("system", "copies"), [("Darwin", True), ("Linux", False)])
def test_micromamba_config_copies_packages_only_on_macos(monkeypatch, tmp_path, system, copies):
    """An existing config gains proto's settings once, keeps the user's own lines, and copies only on macOS."""
    monkeypatch.setattr("proto_tools.utils.tool_instance.platform.system", lambda: system)
    condarc = tmp_path / "condarc"
    condarc.write_text("register_envs: true\nssl_verify: /corp/ca.pem\n")

    ToolInstance._configure_micromamba_root(tmp_path)
    ToolInstance._configure_micromamba_root(tmp_path)

    expected = ["register_envs: false", "ssl_verify: /corp/ca.pem"] + ["always_copy: true"] * copies
    assert sorted(condarc.read_text().splitlines()) == sorted(expected)
