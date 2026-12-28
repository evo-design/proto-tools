"""tests/tool_infra_tests/test_standalone_helpers.py.

Tests for standalone_helpers.py.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from proto_tools.utils.device import accelerator_probe
from proto_tools.utils.standalone_helpers_source.standalone_helpers import (
    _parse_cuda_indices,
    get_subprocess_device_env,
)
from proto_tools.utils.standalone_helpers_source.standalone_helpers import device as device_helpers
from tests._gpu_mocks import fake_gpus

# Saved before the autouse fixture below swaps it out, so its own tests can exercise the real one.
_real_gpu_shares_system_memory = device_helpers.gpu_shares_system_memory

# ── Consistency: standalone_helpers vs main codebase ──────────────────────────


def _host_pin(*indices: int) -> str:
    """Return the CUDA_VISIBLE_DEVICES the host's cuda probe pins visible ``indices`` to."""
    return accelerator_probe("cuda").pin_env(list(indices))["CUDA_VISIBLE_DEVICES"]


def test_get_subprocess_device_env_hides_cuda_on_cpu_as_the_host_does():
    """A cpu subprocess sees no NVIDIA GPU, as the host's cuda probe hides it."""
    expected = accelerator_probe("cuda").hide_env()["CUDA_VISIBLE_DEVICES"]
    assert get_subprocess_device_env("cpu")["CUDA_VISIBLE_DEVICES"] == expected


@fake_gpus(8)
def test_get_subprocess_device_env_matches_host_pinning_with_parent(monkeypatch):
    """Verify device mapping matches when parent has CUDA_VISIBLE_DEVICES set."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")

    # Test single device mapping
    env = get_subprocess_device_env("cuda:0")
    expected = _host_pin(0)
    assert env["CUDA_VISIBLE_DEVICES"] == expected, "Logical cuda:0 should map to physical GPU 3"

    env = get_subprocess_device_env("cuda:1")
    expected = _host_pin(1)
    assert env["CUDA_VISIBLE_DEVICES"] == expected, "Logical cuda:1 should map to physical GPU 5"

    env = get_subprocess_device_env("cuda:2")
    expected = _host_pin(2)
    assert env["CUDA_VISIBLE_DEVICES"] == expected, "Logical cuda:2 should map to physical GPU 7"

    # Single visible parent device
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    assert get_subprocess_device_env("cuda:0")["CUDA_VISIBLE_DEVICES"] == _host_pin(0)

    # Spaces in the parent value are stripped
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 3, 5 , 7 ")
    assert get_subprocess_device_env("cuda:0")["CUDA_VISIBLE_DEVICES"] == _host_pin(0)


@fake_gpus(8)
def test_get_subprocess_device_env_matches_multi_device(monkeypatch):
    """Verify multi-device handling matches between standalone and main."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,5,7")

    # Test multi-device shorthand: cuda:2,3
    env = get_subprocess_device_env("cuda:2,3")
    expected = _host_pin(2, 3)
    assert env["CUDA_VISIBLE_DEVICES"] == expected, "cuda:2,3 should map to physical GPUs 5,7"

    # Test multi-device verbose: cuda:0,cuda:1
    env = get_subprocess_device_env("cuda:0,cuda:1")
    expected = _host_pin(0, 1)
    assert env["CUDA_VISIBLE_DEVICES"] == expected, "cuda:0,cuda:1 should map to physical GPUs 0,1"


# ── Standalone helpers specific tests ─────────────────────────────────────────


def test_get_subprocess_device_env_returns_full_env():
    """Verify get_subprocess_device_env returns a complete environment dict."""
    env = get_subprocess_device_env("cpu")

    # Should be a dict
    assert isinstance(env, dict)

    # Should contain CUDA_VISIBLE_DEVICES
    assert "CUDA_VISIBLE_DEVICES" in env

    # Should contain other environment variables (it's a copy of os.environ)
    assert "PATH" in env


def test_get_subprocess_device_env_doesnt_modify_parent_env(monkeypatch):
    """Verify get_subprocess_device_env doesn't modify os.environ."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    original = os.environ.get("CUDA_VISIBLE_DEVICES")

    # Get subprocess env for different device
    env = get_subprocess_device_env("cuda:1")

    # Original environment should be unchanged
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == original

    # Returned env should have mapped value
    assert env["CUDA_VISIBLE_DEVICES"] != original


def test_get_subprocess_device_env_silent_without_parent_cuda_visible_devices(monkeypatch, caplog):
    """No parent CUDA_VISIBLE_DEVICES: fall back to logical indices without warning."""
    import logging

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with caplog.at_level(logging.WARNING):
        env = get_subprocess_device_env("cuda:0")

    assert env["CUDA_VISIBLE_DEVICES"] == "0", "Falls back to the logical index directly"
    assert not any("CUDA_VISIBLE_DEVICES not set" in record.message for record in caplog.records)


def test_get_subprocess_device_env_rejects_invalid_device_format(monkeypatch):
    """Invalid device format raises ValueError naming the bad input."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")

    with pytest.raises(ValueError, match="unrecognized device 'invalid-device-string'"):
        get_subprocess_device_env("invalid-device-string")


def test_get_subprocess_device_env_rejects_index_out_of_range(monkeypatch):
    """Out-of-range device index raises RuntimeError naming the bad index and parent state."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")  # Only 2 devices

    with pytest.raises(RuntimeError, match="device index 5 out of range"):
        get_subprocess_device_env("cuda:5")


# ── Edge cases ────────────────────────────────────────────────────────────────


def test_get_subprocess_device_env_multi_device_non_contiguous_mapping(monkeypatch):
    """Verify multi-device mapping with non-contiguous parent devices.

    Parent CUDA_VISIBLE_DEVICES=0,3,5 (3 physical GPUs).
    Requesting cuda:0,2 (logical indices 0 and 2) should map to
    physical GPUs 0 and 5, giving CUDA_VISIBLE_DEVICES=0,5.
    """
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,3,5")

    env = get_subprocess_device_env("cuda:0,2")

    assert env["CUDA_VISIBLE_DEVICES"] == "0,5"


@pytest.mark.parametrize("parent", ["", "x,0", "1,1"])
def test_get_subprocess_device_env_hidden_parent(monkeypatch, parent):
    """A parent CUDA_VISIBLE_DEVICES that hides every GPU gives a subprocess none either."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", parent)
    with pytest.raises(RuntimeError, match="out of range"):
        get_subprocess_device_env("cuda:0")


# ── JAX environment variables ─────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _discrete_gpu(monkeypatch):
    """Model a discrete GPU unless a test says otherwise, whatever GPU the test host has."""
    monkeypatch.setattr(device_helpers, "gpu_shares_system_memory", lambda: False)


def test_gpu_subprocess_keeps_jax_preallocation_off_on_integrated_gpu(monkeypatch):
    """On a GPU that shares system memory, preallocating 75% of it starves the host.

    earlyoom then SIGTERMs the subprocess and the memory watchdog can kill the whole user session,
    so the worker's no-preallocation settings stay in place.
    """
    monkeypatch.setattr(device_helpers, "gpu_shares_system_memory", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")

    env = get_subprocess_device_env("cuda:0")

    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["XLA_PYTHON_CLIENT_ALLOCATOR"] == "platform"
    assert "JAX_PLATFORMS" not in env


class _FakeLibcuda:
    """libcuda stand-in whose cuDeviceGetAttribute reports the given CU_DEVICE_ATTRIBUTE_INTEGRATED."""

    def __init__(self, integrated: int) -> None:
        self.integrated = integrated

    def cuInit(self, flags):
        return 0

    def cuDeviceGet(self, device, ordinal):
        return 0

    def cuDeviceGetAttribute(self, value, attribute, device):
        value._obj.value = self.integrated if attribute == 18 else 0
        return 0


def _missing_libcuda(name):
    raise OSError(f"{name}: cannot open shared object file")


@pytest.mark.parametrize(
    ("cdll", "exit_code"),
    [
        (lambda name: _FakeLibcuda(integrated=0), 1),  # discrete GPU
        (lambda name: _FakeLibcuda(integrated=1), 0),  # integrated GPU
    ],
    ids=["discrete", "integrated"],
)
def test_integrated_gpu_query_reads_the_driver_integrated_attribute(monkeypatch, cdll, exit_code):
    """The child's query exits 0 only for a driver-reported integrated GPU."""
    monkeypatch.setattr("ctypes.CDLL", cdll)
    with pytest.raises(SystemExit) as exited:
        exec(device_helpers._INTEGRATED_GPU_QUERY, {})  # noqa: S102
    assert exited.value.code == exit_code


@pytest.mark.parametrize(
    ("outcome", "shares"),
    [
        (subprocess.CompletedProcess([], 0), True),
        (subprocess.CompletedProcess([], 1), False),
        (subprocess.TimeoutExpired("python", 60), False),
        (OSError("no interpreter"), False),
    ],
    ids=["integrated", "discrete-or-crashed", "timeout", "spawn-failed"],
)
def test_gpu_shares_system_memory_asks_a_child_process(monkeypatch, outcome, shares):
    """The answer comes from the child's exit code, and the caller itself never loads libcuda."""

    def fake_run(*args, **kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(device_helpers.subprocess, "run", fake_run)
    monkeypatch.setattr("ctypes.CDLL", _missing_libcuda)
    assert _real_gpu_shares_system_memory.__wrapped__() is shares


def test_gpu_subprocess_removes_jax_preallocation_restrictions(monkeypatch):
    """GPU subprocesses should allow JAX preallocation (ephemeral process)."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    # Simulate persistent_worker.py having set these restrictions
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

    env = get_subprocess_device_env("cuda:0")

    # Subprocess gets GPU access; preallocation restrictions should be removed
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in env
    assert "XLA_PYTHON_CLIENT_ALLOCATOR" not in env
    assert "JAX_PLATFORMS" not in env


def test_cpu_subprocess_sets_jax_platforms_cpu(monkeypatch):
    """CPU subprocesses should set JAX_PLATFORMS=cpu."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    env = get_subprocess_device_env("cpu")

    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["JAX_PLATFORMS"] == "cpu"


def test_gpu_subprocess_removes_jax_platforms_if_inherited(monkeypatch):
    """GPU subprocesses should remove JAX_PLATFORMS if inherited from parent."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")  # Leftover from parent

    env = get_subprocess_device_env("cuda:0")

    # Subprocess gets GPU; should not be forced to CPU
    assert "JAX_PLATFORMS" not in env


def test_multi_gpu_subprocess_removes_jax_restrictions(monkeypatch):
    """Multi-GPU subprocesses should also remove JAX preallocation restrictions."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,5,7")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

    env = get_subprocess_device_env("cuda:2,3")

    assert env["CUDA_VISIBLE_DEVICES"] == "5,7"
    assert "XLA_PYTHON_CLIENT_PREALLOCATE" not in env
    assert "XLA_PYTHON_CLIENT_ALLOCATOR" not in env


# ── resolve_weights_dir ──────────────────────────────────────────────────────

from proto_tools.utils.standalone_helpers_source.standalone_helpers import (  # noqa: E402 -- grouped with tests below
    resolve_weights_dir,
)


def test_resolve_weights_dir_default_uses_proto_home(monkeypatch, tmp_path):
    """Default mode (no PROTO_MODEL_CACHE) returns {PROTO_HOME}/proto_model_cache/{tool}/weights."""
    proto_home = tmp_path / ".proto"
    monkeypatch.setenv("PROTO_HOME", str(proto_home))
    monkeypatch.delenv("PROTO_MODEL_CACHE", raising=False)
    monkeypatch.delenv("PROTO_FAMPNN_WEIGHTS_DIR", raising=False)

    result = resolve_weights_dir("fampnn")

    assert result == str(proto_home / "proto_model_cache" / "fampnn" / "weights")
    assert os.path.isdir(result)


def test_resolve_weights_dir_in_env_explicit(monkeypatch, tmp_path):
    """Explicit PROTO_MODEL_CACHE=IN_ENV stores weights in the tool venv."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", "IN_ENV")
    monkeypatch.setenv("TOOL_VENV_PATH", str(tmp_path))
    monkeypatch.delenv("PROTO_FAMPNN_WEIGHTS_DIR", raising=False)

    result = resolve_weights_dir("fampnn")

    assert result == str(tmp_path / "model_weight_cache")


def test_resolve_weights_dir_shared_path_mode(monkeypatch, tmp_path):
    """Absolute path mode returns /path/{toolkit}/weights/."""
    shared = tmp_path / "shared_weights"
    shared.mkdir()
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(shared))
    monkeypatch.delenv("PROTO_PROTENIX_WEIGHTS_DIR", raising=False)

    result = resolve_weights_dir("protenix")

    assert result == str(shared / "protenix" / "weights")
    assert os.path.isdir(result)


def test_resolve_weights_dir_none_mode(monkeypatch, tmp_path):
    """NONE mode falls back to {venv}/weights/ (matching shell helper)."""
    venv = tmp_path / "tool_env"
    venv.mkdir()
    monkeypatch.setenv("PROTO_MODEL_CACHE", "NONE")
    monkeypatch.setenv("VENV_PATH", str(venv))
    monkeypatch.delenv("PROTO_BOLTZ2_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("TOOL_VENV_PATH", raising=False)

    result = resolve_weights_dir("boltz2")

    assert result == str(venv / "weights")
    assert os.path.isdir(result)


def test_resolve_weights_dir_per_tool_override_beats_mode(monkeypatch, tmp_path):
    """PROTO_{TOOL}_WEIGHTS_DIR overrides PROTO_MODEL_CACHE."""
    override_dir = tmp_path / "my_custom_dir"
    monkeypatch.setenv("PROTO_MODEL_CACHE", "NONE")
    monkeypatch.setenv("PROTO_FAMPNN_WEIGHTS_DIR", str(override_dir))

    result = resolve_weights_dir("fampnn")

    assert result == str(override_dir)
    assert os.path.isdir(result)


def test_resolve_weights_dir_per_tool_override_beats_in_env(monkeypatch, tmp_path):
    """PROTO_{TOOL}_WEIGHTS_DIR overrides IN_ENV mode too."""
    override_dir = tmp_path / "override"
    monkeypatch.setenv("PROTO_MODEL_CACHE", "IN_ENV")
    monkeypatch.setenv("TOOL_VENV_PATH", str(tmp_path / "venv"))
    monkeypatch.setenv("PROTO_ESM_IF1_WEIGHTS_DIR", str(override_dir))

    result = resolve_weights_dir("esm_if1")

    assert result == str(override_dir)


def test_resolve_weights_dir_in_env_no_venv_raises(monkeypatch):
    """IN_ENV with no TOOL_VENV_PATH/VENV_PATH raises RuntimeError naming the toolkit."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", "IN_ENV")
    monkeypatch.delenv("TOOL_VENV_PATH", raising=False)
    monkeypatch.delenv("VENV_PATH", raising=False)
    monkeypatch.delenv("PROTO_FAMPNN_WEIGHTS_DIR", raising=False)

    with pytest.raises(RuntimeError, match=r"resolve_weights_dir.*'fampnn'.*IN_ENV"):
        resolve_weights_dir("fampnn")


# ── oom (GPU OOM detection / cleanup / actionable errors) ────────────────────

from proto_tools.utils.standalone_helpers_source.standalone_helpers import (  # noqa: E402 -- grouped with tests below
    GpuOutOfMemoryError,
    is_gpu_oom,
    oom_guard,
    raise_oom,
    release_gpu_memory,
)


@pytest.mark.parametrize(
    "text",
    [
        "CUDA out of memory. Tried to allocate 2.00 GiB",  # torch marker
        "jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Failed to allocate 2GB",  # JAX marker
        "MPS backend out of memory (MPS allocated: 17.97 GB, other allocations: 1.02 GB, max allowed: 18.13 GB)",
    ],
)
def test_is_gpu_oom_detects_markers(text):
    """Torch and JAX OOM markers are detected from both strings and exceptions."""
    assert is_gpu_oom(text)
    assert is_gpu_oom(RuntimeError(text))


@pytest.mark.parametrize("text", ["ValueError: bad input", ""])
def test_is_gpu_oom_ignores_non_oom(text):
    assert not is_gpu_oom(text)


@pytest.mark.parametrize(
    ("cuda_initialized", "mps_available", "emptied"),
    [(True, False, ["cuda"]), (False, True, ["mps"]), (False, False, [])],
)
def test_release_gpu_memory_empties_only_kinds_in_use(monkeypatch, cuda_initialized, mps_available, emptied):
    """Only the GPU kinds this process actually uses get their cache emptied."""
    from proto_tools.utils.standalone_helpers_source.standalone_helpers import oom

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_initialized=lambda: cuda_initialized),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps_available)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    calls: list[str] = []
    monkeypatch.setattr(oom, "empty_cache", calls.append)
    release_gpu_memory()
    assert calls == emptied


def test_release_gpu_memory_without_torch(monkeypatch):
    """A torch-free (JAX-only) env still gets ``gc.collect`` and no error."""
    from proto_tools.utils.standalone_helpers_source.standalone_helpers import oom

    monkeypatch.setitem(sys.modules, "torch", None)
    calls: list[str] = []
    monkeypatch.setattr(oom, "empty_cache", calls.append)
    release_gpu_memory()
    assert calls == []


def test_raise_oom_is_actionable_and_chained():
    cause = RuntimeError("CUDA out of memory")
    with pytest.raises(GpuOutOfMemoryError) as exc_info:
        raise_oom("protenix", cause, hint="lower num_diffusion_samples or use a larger GPU.")
    msg = str(exc_info.value)
    assert "protenix" in msg and "ran out of GPU memory" in msg and "lower num_diffusion_samples" in msg
    assert exc_info.value.__cause__ is cause


def test_oom_guard_converts_cuda_oom():
    with pytest.raises(GpuOutOfMemoryError, match="chai1"), oom_guard("chai1", hint="reduce tokens"):
        raise RuntimeError("CUDA out of memory")


def test_oom_guard_passes_through_non_oom():
    with pytest.raises(ValueError, match="bad input"), oom_guard("chai1"):
        raise ValueError("bad input")


def test_resolve_weights_dir_no_proto_home_falls_back_to_default(monkeypatch, tmp_path):
    """When PROTO_HOME is also unset, falls back to ~/.proto/proto_model_cache/."""
    monkeypatch.delenv("TOOL_VENV_PATH", raising=False)
    monkeypatch.delenv("VENV_PATH", raising=False)
    monkeypatch.delenv("PROTO_HOME", raising=False)
    monkeypatch.delenv("PROTO_MODEL_CACHE", raising=False)
    monkeypatch.delenv("PROTO_FAMPNN_WEIGHTS_DIR", raising=False)

    result = resolve_weights_dir("fampnn")

    home = os.path.expanduser("~")
    assert result == os.path.join(home, ".proto", "proto_model_cache", "fampnn", "weights")


def test_parse_cuda_indices_invalid():
    assert _parse_cuda_indices("cuda:abc") is None
    assert _parse_cuda_indices("cuda:0,abc") is None


@pytest.mark.parametrize(
    "device,expected",
    [("cuda:0,1,2", [0, 1, 2]), ("cuda:0", [0]), ("cpu", None)],
    ids=["multi", "single", "cpu-returns-none"],
)
def test_parse_cuda_indices_valid(device, expected):
    assert _parse_cuda_indices(device) == expected


# ── run_teed (subprocess capture + verbose tee) ───────────────────────────────

from proto_tools.utils.standalone_helpers_source.standalone_helpers import run_teed  # noqa: E402


@pytest.mark.parametrize("verbose", [False, True])
def test_run_teed_always_captures_output(verbose):
    """stdout/stderr are captured regardless of verbose, so an OOM in stderr is always inspectable."""
    code = "import sys; sys.stdout.write('out-marker'); sys.stderr.write('CUDA out of memory'); sys.exit(3)"
    returncode, out, err = run_teed([sys.executable, "-c", code], verbose=verbose)
    assert returncode == 3
    assert "out-marker" in out
    assert "CUDA out of memory" in err


def test_run_teed_tees_to_terminal_when_verbose(capsys):
    """verbose=True also streams the captured output to this process's streams."""
    returncode, _out, _err = run_teed([sys.executable, "-c", "import sys; sys.stderr.write('teed-line')"], verbose=True)
    assert returncode == 0
    assert "teed-line" in capsys.readouterr().err


# ── get_jax_memory_stats ──────────────────────────────────────────────────────

from types import SimpleNamespace  # noqa: E402

from proto_tools.utils.standalone_helpers_source.standalone_helpers.memory import (  # noqa: E402
    JAX_UNTRACKED_MEMORY_REASON,
    get_jax_memory_stats,
    get_pytorch_memory_stats,
)


def test_get_pytorch_memory_stats_reports_process_memory_for_cpu(monkeypatch):
    """PyTorch tracks no CPU tensor allocations, so a CPU device reports the worker process's memory, without torch."""
    monkeypatch.setitem(sys.modules, "torch", None)
    stats = get_pytorch_memory_stats("cpu")
    assert stats["available"] and stats["scope"] == "process", stats
    assert stats["max_allocated_bytes"] > 0
    if sys.platform.startswith("linux"):
        assert 0 < stats["allocated_bytes"] <= stats["max_allocated_bytes"]


def test_process_memory_peak_is_never_below_current(monkeypatch):
    """Linux updates ``ru_maxrss`` lazily, so current RSS can read above it; the reported peak covers current."""
    import io

    from proto_tools.utils.standalone_helpers_source.standalone_helpers import memory

    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory.resource, "getrusage", lambda _who: SimpleNamespace(ru_maxrss=100))  # KiB
    monkeypatch.setattr(memory.os, "sysconf", lambda _name: 4096)
    monkeypatch.setattr(memory, "open", lambda _path: io.StringIO("0 50 0 0 0 0 0"), raising=False)  # 50 pages
    stats = memory._process_memory_stats()
    assert stats["allocated_bytes"] == 50 * 4096
    assert stats["max_allocated_bytes"] == 50 * 4096


def test_get_jax_memory_stats_reports_untracked_allocator(monkeypatch):
    """A device whose allocator tracks no stats (memory_stats() is None) reports a clear reason."""
    device = SimpleNamespace(memory_stats=lambda: None, device_kind="gpu")
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(devices=lambda: [device]))
    assert get_jax_memory_stats(0) == {"available": False, "framework": "jax", "reason": JAX_UNTRACKED_MEMORY_REASON}


def test_msa_rows_report_warns_only_when_a_sent_alignment_never_loads(caplog):
    """A chain sent rows but loaded only its query warns; query-only chains and partial loads do not."""
    import logging

    from proto_tools.utils.standalone_helpers_source.standalone_helpers.msa_usage import (
        count_a3m_rows,
        report_msa_rows_loaded,
    )

    assert count_a3m_rows(">q\nMKT\n>h1\nMKA\n") == 2
    assert count_a3m_rows(None) == 0
    with caplog.at_level(logging.INFO):
        report_msa_rows_loaded("tool", loaded={"A": 1, "B": 1, "C": 40}, sent={"A": 120, "B": 1, "C": 120})
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["tool: supplied MSA did not reach the model for chain(s) A; it loaded only the query"]


# ── Kind dispatch ────────────────────────────────────────────────────────────

from proto_tools.utils.env_runner import run_in_env  # noqa: E402
from proto_tools.utils.standalone_helpers_source.standalone_helpers import (  # noqa: E402
    device_kind,
    resolve_jax_device,
)

_DEVICE_HELPERS_CHECK = Path(__file__).resolve().parent / "_device_helpers_env_check.py"


@pytest.mark.parametrize(
    ("device", "kind"),
    [("cpu", "cpu"), ("cuda", "cuda"), ("cudax2", "cuda"), ("cuda:0,cuda:1", "cuda"), ("mps", "mps"), ("mps:0", "mps")],
)
def test_device_kind(device, kind):
    assert device_kind(device) == kind


@pytest.mark.parametrize("device", ["gpu", "mpsx", "cudas"])
def test_device_kind_rejects_unknown_devices(device):
    with pytest.raises(ValueError, match="unrecognized device"):
        device_kind(device)


def test_get_subprocess_device_env_leaves_mps_unchanged(monkeypatch):
    """The Apple GPU has no visibility variable, so a CLI subprocess gets the worker's env as is."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert get_subprocess_device_env("mps:0") == dict(os.environ)


def test_resolve_jax_device_refuses_mps():
    with pytest.raises(ValueError, match="no Apple GPU backend"):
        resolve_jax_device("mps:0")


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_device_helpers_dispatch_on_kind_in_a_torch_env():
    output = run_in_env("mock_mps_tool", script=str(_DEVICE_HELPERS_CHECK), timeout=1800)
    assert "DEVICE_HELPERS_OK" in output, output


@pytest.mark.uses_gpu(kind="mps")
@pytest.mark.pins_backend("reference")
def test_device_helpers_on_the_apple_gpu():
    """Memory stats, seeding, moves and cache freeing run on mps:0 for real."""
    output = run_in_env("mock_mps_tool", script=str(_DEVICE_HELPERS_CHECK), device="mps", timeout=1800)
    assert "MPS_HELPERS_OK" in output, output
