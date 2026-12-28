"""Tests for per-backend environments and workers."""

import hashlib
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from proto_tools import backends
from proto_tools.backends import REFERENCE, BackendSpec, register_backend
from proto_tools.cli import main as cli_main
from proto_tools.tools.testing.mock_mps_tool import MockMPSToolConfig, MockMPSToolInput, run_mock_mps_tool
from proto_tools.tools.testing.mock_mps_tool._backend import MOCK_METAL
from proto_tools.utils.device_manager import DeviceManager
from proto_tools.utils.env_runner import run_in_env
from proto_tools.utils.platforms import toolkit_platforms_dir
from proto_tools.utils.tool_instance import ToolInstance
from proto_tools.utils.tool_versions import hashed_files
from tests._gpu_mocks import fake_gpus
from tests._mock_backend import MOCKBE

_TOOLKIT = "mock_mps_tool"
_TOOLKIT_DIR = ToolInstance._find_tool_dir(_TOOLKIT)


def _write_env_def(folder: Path) -> Path:
    """Create a minimal own-env folder (worker, setup.sh, python_version.txt) and return it."""
    folder.mkdir(parents=True)
    (folder / "inference.py").write_text("# stub\n")
    (folder / "setup.sh").write_text("#!/bin/bash\n")
    (folder / "python_version.txt").write_text("default: 3.12\n")
    return folder


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    """Resolve toolkits from a tmp_path layout, with shared envs in its own shared_envs/."""
    tool_dirs: dict[str, Path] = {}
    envs_root = tmp_path / "shared_envs"
    monkeypatch.setattr(ToolInstance, "_get_tool_dirs", classmethod(lambda cls: tool_dirs))
    monkeypatch.setattr(ToolInstance, "_shared_envs_root", classmethod(lambda cls: envs_root))
    return {"root": tmp_path, "tool_dirs": tool_dirs, "envs_root": envs_root}


# ── Folders and env names ─────────────────────────────────────────────────────


def test_reference_keeps_the_toolkit_env_and_an_alternative_backend_gets_its_own():
    assert ToolInstance._resolve_env_def(_TOOLKIT) == (_TOOLKIT_DIR / "standalone", _TOOLKIT)
    assert ToolInstance._resolve_env_def(_TOOLKIT, MOCK_METAL) == (
        _TOOLKIT_DIR / "standalone_mock_metal",
        "mock_mps_tool__mock_metal",
    )
    assert ToolInstance._find_script(_TOOLKIT, MOCK_METAL) == _TOOLKIT_DIR / "standalone_mock_metal" / "inference.py"


def test_a_backend_without_a_folder_runs_the_reference_worker_and_env():
    assert ToolInstance._resolve_env_def(_TOOLKIT, MOCKBE) == ToolInstance._resolve_env_def(_TOOLKIT)
    assert ToolInstance._find_script(_TOOLKIT, MOCKBE) == ToolInstance._find_script(_TOOLKIT)
    assert ToolInstance._qualified_name(_TOOLKIT, MOCKBE) == _TOOLKIT


def test_a_backend_folder_can_share_an_env(fake_tools):
    """A standalone_<backend>/ holding shared_env.txt runs its own worker in the shared env, under its name."""
    tool_dir = fake_tools["root"] / "alpha"
    _write_env_def(tool_dir / "standalone")
    metal = tool_dir / "standalone_metal"
    metal.mkdir()
    (metal / "run.py").write_text("# stub\n")
    (metal / "shared_env.txt").write_text("family\n")
    _write_env_def(fake_tools["envs_root"] / "family")
    fake_tools["tool_dirs"]["alpha"] = tool_dir

    assert ToolInstance._resolve_env_def("alpha", "metal") == (fake_tools["envs_root"] / "family", "family")
    assert ToolInstance._find_script("alpha", "metal") == metal / "run.py"
    assert ToolInstance._resolve_env_def("alpha") == (tool_dir / "standalone", "alpha")


def test_an_out_of_tree_suffix_composes_with_the_backend_suffix(fake_tools, monkeypatch):
    tool_dir = fake_tools["root"] / "alpha"
    _write_env_def(tool_dir / "standalone_metal")
    fake_tools["tool_dirs"]["alpha"] = tool_dir
    package = "mypkg.tools.scoring.alpha"
    monkeypatch.setattr(ToolInstance, "_external_package", classmethod(lambda cls, _toolkit, _dir: package))

    digest = hashlib.sha256(package.encode()).hexdigest()[:8]
    assert ToolInstance._resolve_env_def("alpha", "metal")[1] == f"alpha__metal__ext_{digest}"


# ── Names and aliases ─────────────────────────────────────────────────────────


def _spec(name, *aliases):
    return BackendSpec(name=name, label=name, description="Test backend.", aliases=frozenset(aliases))


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (_spec("alpha_engine", "mock-metal"), "Alias 'mock-metal' of backend 'alpha_engine' is already the alias"),
        (_spec("alpha_engine", MOCK_METAL), "Alias 'mock_metal' of backend 'alpha_engine' is already a backend"),
        (_spec("mock-metal"), "lowercase identifier"),
        (_spec("mock__metal"), "without '__'"),
        (_spec("alpha_engine", "Alpha Engine"), "must be lowercase, without spaces"),
    ],
)
def test_register_backend_refuses_a_malformed_name_or_a_clashing_alias(monkeypatch, spec, match):
    """An alias names one backend everywhere, so it may not collide with any backend's name or alias."""
    monkeypatch.setattr(backends, "_BACKENDS", dict(backends._BACKENDS))
    monkeypatch.setattr(backends, "_ALIASES", dict(backends._ALIASES))
    with pytest.raises(ValueError, match=match):
        register_backend(spec)


def test_a_name_taken_by_an_alias_cannot_be_registered(monkeypatch):
    monkeypatch.setattr(backends, "_BACKENDS", dict(backends._BACKENDS))
    monkeypatch.setattr(backends, "_ALIASES", dict(backends._ALIASES))
    register_backend(_spec("alpha_engine", "alpha"))
    with pytest.raises(ValueError, match="'alpha' is already the alias of backend 'alpha_engine'"):
        register_backend(_spec("alpha"))


def _eject_cli(toolkit, backend, tmp_path):
    """Run ``proto-tools eject-standalone``, raising the message of an error it reports as a ValueError."""
    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        code = cli_main(["eject-standalone", toolkit, "--dir", str(tmp_path), "--backend", backend])
    if code:
        assert code == 2
        raise ValueError(err.getvalue().strip().removeprefix("error: "))


_ENTRY_POINTS = [
    pytest.param(lambda toolkit, backend, _tmp: ToolInstance(toolkit, backend=backend), id="ToolInstance"),
    pytest.param(lambda toolkit, backend, _tmp: ToolInstance.get(toolkit, backend=backend), id="get"),
    pytest.param(
        lambda toolkit, backend, _tmp: ToolInstance.persist_tool(toolkit, backend=backend).__enter__(),
        id="persist_tool",
    ),
    pytest.param(lambda toolkit, backend, _tmp: run_in_env(toolkit, backend=backend, code="pass"), id="run_in_env"),
    pytest.param(
        lambda toolkit, backend, tmp: ToolInstance.eject_standalone(toolkit, tmp, backend), id="eject_standalone"
    ),
    pytest.param(_eject_cli, id="cli_eject"),
]


@pytest.mark.parametrize("backend", ["mock_metla", MOCKBE], ids=["misspelled", "not_implemented_here"])
@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_an_invalid_backend_is_refused_at_every_entry_point(tmp_path, monkeypatch, entry_point, backend):
    """A name the toolkit does not implement fails, listing the valid names, instead of running reference."""
    monkeypatch.setattr(ToolInstance, "_ensure_env", lambda self: pytest.fail("built an env for an invalid backend"))
    with ToolInstance.scope(), pytest.raises(ValueError) as caught:
        entry_point(_TOOLKIT, backend, tmp_path)
    assert str(caught.value) == (
        f"mock_mps_tool: invalid backend {backend!r}; valid backends: reference, mock_metal (aliases: mock-metal)"
    )
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS)
def test_an_unknown_toolkit_is_reported_before_the_backend(tmp_path, entry_point):
    with ToolInstance.scope(), pytest.raises(ValueError, match=r"^Invalid toolkit: 'no_such_tool'"):
        entry_point("no_such_tool", MOCK_METAL, tmp_path)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("entry_point", _ENTRY_POINTS[:3] + _ENTRY_POINTS[4:5])
def test_an_alias_resolves_to_its_backend(tmp_path, entry_point):
    with ToolInstance.scope():
        result = entry_point(_TOOLKIT, "mock-metal", tmp_path)
        if isinstance(result, Path):
            assert result.name == "mock_mps_tool__mock_metal"
        else:
            assert (result.backend, result.qualified_name) == (MOCK_METAL, "mock_mps_tool__mock_metal")


def test_a_config_takes_an_alias_and_refuses_an_invalid_backend():
    assert MockMPSToolConfig(backend="mock-metal").backend == MOCK_METAL
    with pytest.raises(
        ValueError, match=r"invalid backend 'mock_metla'; valid backends: reference, mock_metal \(aliases: mock-metal\)"
    ):
        MockMPSToolConfig(backend="mock_metla")


def test_proto_backend_takes_an_alias(monkeypatch):
    monkeypatch.setenv("PROTO_BACKEND", "mock-metal")
    assert MockMPSToolConfig()._env_backend() == MOCK_METAL


# ── Overrides ─────────────────────────────────────────────────────────────────


def test_each_folder_has_its_own_override(tmp_path, monkeypatch):
    reference_dir = _write_env_def(tmp_path / "reference")
    metal_dir = _write_env_def(tmp_path / "metal")
    monkeypatch.setenv("PROTO_MOCK_MPS_TOOL_STANDALONE_DIR", str(reference_dir))
    monkeypatch.setenv("PROTO_MOCK_MPS_TOOL__MOCK_METAL_STANDALONE_DIR", str(metal_dir))

    metal_def, metal_name = ToolInstance._resolve_env_def(_TOOLKIT, MOCK_METAL)
    assert metal_def == metal_dir.resolve()
    assert (
        metal_name == f"mock_mps_tool__mock_metal__override_{hashlib.sha256(str(metal_def).encode()).hexdigest()[:8]}"
    )
    assert ToolInstance._resolve_env_def(_TOOLKIT)[0] == reference_dir.resolve()
    # A backend without a folder runs the reference env, overridden or not
    assert ToolInstance._resolve_env_def(_TOOLKIT, MOCKBE)[0] == reference_dir.resolve()
    assert toolkit_platforms_dir(_TOOLKIT, MOCK_METAL) == metal_dir.resolve()


def test_eject_copies_the_backend_folder_under_its_qualified_name(tmp_path):
    dest = ToolInstance.eject_standalone(_TOOLKIT, tmp_path, MOCK_METAL)
    assert dest == tmp_path.resolve() / "mock_mps_tool__mock_metal"
    assert {p.name for p in dest.iterdir()} == {"setup.sh", "python_version.txt", "platforms.yaml"}


# ── Platforms ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("backend", "folder"),
    [(MOCK_METAL, "standalone_mock_metal"), (MOCKBE, "standalone")],
)
def test_platforms_are_read_from_the_backend_folder(backend, folder):
    assert toolkit_platforms_dir(_TOOLKIT, backend) == _TOOLKIT_DIR / folder


# ── Instances ─────────────────────────────────────────────────────────────────


def test_each_backend_folder_gets_its_own_cached_instance(monkeypatch):
    monkeypatch.setattr(
        ToolInstance, "_toolkit_backends", classmethod(lambda cls, _toolkit: [REFERENCE, MOCK_METAL, MOCKBE])
    )
    with ToolInstance.scope():
        reference = ToolInstance.get(_TOOLKIT)
        metal = ToolInstance.get(_TOOLKIT, backend=MOCK_METAL)
        assert metal is not reference
        assert (reference._cache_keys, metal._cache_keys) == ({_TOOLKIT}, {"mock_mps_tool__mock_metal"})
        assert metal.env_path != reference.env_path
        assert ToolInstance.get(_TOOLKIT, backend=MOCKBE) is reference


def test_dispatch_routes_to_the_instance_of_the_config_backend(monkeypatch):
    monkeypatch.setattr(ToolInstance, "run", lambda self, _input, **_kwargs: {"ran": self.qualified_name})
    with ToolInstance.scope():
        ToolInstance.get(_TOOLKIT)
        ToolInstance.get(_TOOLKIT, backend=MOCK_METAL)
        for backend, expected in ((MOCK_METAL, "mock_mps_tool__mock_metal"), (REFERENCE, _TOOLKIT)):
            config = MockMPSToolConfig(backend=backend, device="cpu")
            assert ToolInstance.dispatch(_TOOLKIT, {}, config=config) == {"ran": expected}


def _auto_persist_scope(reference, metal_config):
    with ToolInstance._auto_persist_scope(_TOOLKIT, backend=MOCK_METAL, instance=reference):
        pass  # pragma: no cover -- scope body shouldn't run


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(_auto_persist_scope, id="auto_persist_scope"),
        pytest.param(
            lambda reference, config: ToolInstance.dispatch(_TOOLKIT, {}, instance=reference, config=config),
            id="dispatch_instance",
        ),
        pytest.param(
            lambda reference, config: ToolInstance.dispatch(_TOOLKIT, {}, instance="slot", config=config),
            id="dispatch_name",
        ),
        pytest.param(
            lambda reference, config: ToolInstance.get(_TOOLKIT, backend=MOCK_METAL, instance_name="slot"),
            id="get_name",
        ),
    ],
)
def test_an_instance_of_another_backend_is_refused(monkeypatch, call):
    """An explicit instance, or one cached under an explicit name, must run the call's backend."""
    monkeypatch.setattr(ToolInstance, "run", lambda self, _input, **_kwargs: {"ran": self.qualified_name})
    with ToolInstance.scope():
        reference = ToolInstance.get(_TOOLKIT, instance_name="slot")
        with pytest.raises(ValueError, match="backend mismatch"):
            call(reference, MockMPSToolConfig(backend=MOCK_METAL, device="cpu"))


# ── Devices without a config ──────────────────────────────────────────────────


class _Placed(Exception):
    """Raised by a stubbed DeviceManager with the device a call asked it for."""


def _placed(monkeypatch):
    """Stub the env build and DeviceManager so a call stops, raising ``_Placed``, at the device it asks for."""
    monkeypatch.setattr(ToolInstance, "_ensure_env", lambda self: None)

    def place(_self, *_args, device, **_kwargs):
        raise _Placed(device)

    monkeypatch.setattr(DeviceManager, "lease", place)
    monkeypatch.setattr(DeviceManager, "request_device", place)


_CONFIGLESS_CALLS = [
    pytest.param(lambda backend: run_in_env(_TOOLKIT, backend=backend, code="pass", device="gpu"), id="run_in_env"),
    pytest.param(lambda backend: ToolInstance._oneshot(_TOOLKIT, {"device": "gpu"}, backend=backend), id="oneshot"),
    pytest.param(
        lambda backend: ToolInstance(_TOOLKIT, backend=backend)._run_persistent({"device": "gpu"}), id="persistent"
    ),
    pytest.param(lambda backend: _raise_placed(ToolInstance(_TOOLKIT, backend=backend)._to("gpu").device), id="to"),
]


def _raise_placed(device):
    raise _Placed(device)


@fake_gpus(1, mps=1)
@pytest.mark.parametrize(("backend", "expected"), [(MOCK_METAL, "mps"), (REFERENCE, "cuda")])
@pytest.mark.parametrize("call", _CONFIGLESS_CALLS)
def test_gpu_resolves_among_the_kinds_of_the_backend_without_a_config(monkeypatch, call, backend, expected):
    _placed(monkeypatch)
    with ToolInstance.scope(), pytest.raises(_Placed) as placed:
        call(backend)
    assert str(placed.value) == expected


@fake_gpus(0, mps=1)
@pytest.mark.parametrize("call", _CONFIGLESS_CALLS)
def test_gpu_refuses_a_backend_whose_kinds_are_not_visible(monkeypatch, call):
    _placed(monkeypatch)
    with ToolInstance.scope(), pytest.raises(ValueError, match=r"needs a GPU, but none is visible \(checked cuda;"):
        call(REFERENCE)


def test_gpu_refuses_a_backend_that_runs_on_no_gpu_kind():
    with pytest.raises(ValueError, match="mock_cpu_tool: backend 'reference' runs on no GPU kind"):
        ToolInstance("mock_cpu_tool")._resolve_device("gpu")


# ── Versions ──────────────────────────────────────────────────────────────────


def test_the_source_hash_covers_a_shared_env_a_backend_folder_names(fake_tools):
    tool_dir = fake_tools["root"] / "alpha"
    _write_env_def(tool_dir / "standalone")
    (tool_dir / "standalone_metal").mkdir()
    (tool_dir / "standalone_metal" / "shared_env.txt").write_text("family\n")
    _write_env_def(fake_tools["envs_root"] / "family")
    fake_tools["tool_dirs"]["alpha"] = tool_dir

    assert "env_metal/setup.sh" in hashed_files(tool_dir)


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
@pytest.mark.pins_backend(REFERENCE, MOCK_METAL)
def test_reference_and_mock_metal_workers_run_side_by_side(monkeypatch):
    """Both envs build, both workers stay alive in one process, and calls switch between them."""
    # mock_metal's hardware check accepts only an Apple silicon Mac
    monkeypatch.setattr("proto_tools.tools.testing.mock_mps_tool._backend.platform_key", lambda: "darwin-arm64")
    inputs = MockMPSToolInput(data_items=[[1.0, 2.0, 3.0, 4.0]])
    with ToolInstance.persist():
        outputs = [
            run_mock_mps_tool(inputs, MockMPSToolConfig(backend=backend, device="cpu"))
            for backend in (REFERENCE, MOCK_METAL, REFERENCE, MOCK_METAL)
        ]
        reference = ToolInstance.get(_TOOLKIT)
        metal = ToolInstance.get(_TOOLKIT, backend=MOCK_METAL)
        assert reference._worker is not None and metal._worker is not None

    assert [output.backend for output in outputs] == [REFERENCE, MOCK_METAL, REFERENCE, MOCK_METAL]
    # mock_metal doubles each value; the reference worker runs its model
    assert outputs[1].results[0].result == outputs[3].results[0].result == [2.0, 4.0, 6.0, 8.0]
    assert outputs[0].results[0].result == outputs[2].results[0].result != [2.0, 4.0, 6.0, 8.0]


@pytest.mark.uses_env
@pytest.mark.pins_backend(MOCK_METAL)
def test_run_in_env_runs_in_the_backend_env_with_its_worker_importable():
    """``run_in_env(backend=...)`` uses that backend's env and puts its own folder's worker on the path."""
    code = (
        "import json, sys\n"
        "from inference import dispatch\n"
        "print(json.dumps({'prefix': sys.prefix, 'results': dispatch({'device': 'cpu', 'data_items': [[1.0, 2.0]]})}))\n"
    )
    output = run_in_env(_TOOLKIT, backend=MOCK_METAL, code=code, device="cpu", timeout=600)

    payload = json.loads(output.strip().splitlines()[-1])
    assert Path(payload["prefix"]).resolve() == ToolInstance(_TOOLKIT, backend=MOCK_METAL).env_path.resolve()
    # Only the mock_metal worker doubles each value
    assert payload["results"]["results"][0]["result"] == [2.0, 4.0]


@pytest.mark.uses_gpu(1, kind="mps")
@pytest.mark.pins_backend(MOCK_METAL)
def test_run_in_env_places_gpu_on_mps_for_a_backend_that_runs_there():
    """Without a config, ``device="gpu"`` resolves among the backend's own kinds, here mock_metal's mps."""
    output = run_in_env(
        _TOOLKIT, backend=MOCK_METAL, code="import os\nprint(os.environ['RUN_IN_ENV_DEVICE'])", device="gpu"
    )
    assert output.strip().splitlines()[-1] == "mps:0"  # DeviceManager leases the one Apple GPU by index
