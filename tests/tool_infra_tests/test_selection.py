"""Tests for ``pytest --tool``, ``--toolkit`` and ``--backend`` (``tests/_selection.py``): what they select, copy and guard."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

from proto_tools.backends import BACKEND_ENV_VAR, REFERENCE, BackendDevices
from proto_tools.tools.testing.mock_cpu_tool.mock_cpu_tool import MockCPUToolConfig
from proto_tools.tools.testing.mock_mps_tool import MockMPSToolConfig
from proto_tools.tools.testing.mock_mps_tool._backend import MOCK_METAL
from proto_tools.tools.testing.mock_mps_tool.mock_mps_tool_pair import MockMPSToolPairConfig
from proto_tools.utils import BaseConfig, GPUToolConfig
from proto_tools.utils.env_runner import run_in_env
from proto_tools.utils.tool_instance import ToolInstance, _active_cache
from tests import _selection as b
from tests import _warm_workers
from tests.conftest import benchmark_twice

_ROOT = Path(__file__).resolve().parents[2]
_BOTH = frozenset({REFERENCE, MOCK_METAL})


_RUN, _PAIR, _CPU = "mock-mps-tool-run", "mock-mps-tool-pair", "mock-cpu-tool-run"


def _config(
    backend: str | None = None,
    use_modal: bool = False,
    tool: list[str] | None = None,
    toolkit: list[str] | None = None,
    benchmark: bool = False,
) -> types.SimpleNamespace:
    values = {
        "--backend": backend,
        "--use-modal": use_modal,
        "--tool": tool,
        "--toolkit": toolkit,
        "--benchmark": benchmark,
        "--benchmark-report": None,
        "--benchmark-app": None,
    }
    return types.SimpleNamespace(getoption=lambda name: values[name])


def _env_check() -> None:
    """A test body that checks mock_mps_tool's env, not one of its tools. Never called."""
    run_in_env("mock_mps_tool", script="check.py")


def _item(
    *,
    tools: tuple[str, ...] = (),
    env_check: bool = False,
    uses_env: bool = True,
    pins: tuple[str, ...] = (),
    benchmark: str | None = None,
) -> types.SimpleNamespace:
    """A collected test of ``tools``, of mock_mps_tool only (``env_check``), or of neither."""
    markers = {}
    if benchmark:
        markers["benchmark"] = pytest.mark.benchmark(benchmark).mark
    if uses_env:
        markers["uses_env"] = pytest.mark.uses_env.mark
    if tools:
        markers["tests_tool"] = pytest.mark.tests_tool(*tools).mark
    if pins:
        markers["pins_backend"] = pytest.mark.pins_backend(*pins).mark
    function = _env_check if env_check else None
    return types.SimpleNamespace(
        nodeid="t",
        stash=pytest.Stash(),
        get_closest_marker=markers.get,
        iter_markers=lambda name: iter([markers[name]] if name in markers else []),
        callspec=None,
        module=None,
        function=function,
    )


def _empty(name: str) -> types.SimpleNamespace:
    """A test marked ``name`` with no arguments."""
    marks = [getattr(pytest.mark, name)().mark]
    return types.SimpleNamespace(nodeid="t", iter_markers=lambda marker: iter(marks if marker == name else []))


# ── Which backend --backend names ────────────────────────────────────────────


@pytest.mark.parametrize(("value", "expected"), [("mock-metal", MOCK_METAL), ("all", b.ALL), (None, None)])
def test_the_requested_backend_is_canonical(value: str | None, expected: str | None) -> None:
    assert b.requested_backend(_config(value)) == expected


def test_a_remote_run_can_name_a_backend() -> None:
    """``--backend`` reaches a deployment: a remote call resolves it and the container honours it."""
    assert b.requested_backend(_config(MOCK_METAL, use_modal=True)) == MOCK_METAL


@pytest.mark.parametrize(
    ("select", "match"),
    [
        (lambda: b.requested_backend(_config("mock_metla")), "Unknown backend 'mock_metla'"),
        (lambda: b.requested_tools(_config(tool=["mock-mps-tool-rnu"])), "--tool: Unknown tool 'mock-mps-tool-rnu'"),
        (lambda: b.requested_toolkits(_config(toolkit=["mock_mps_tol"])), "--toolkit: no toolkit named 'mock_mps_tol'"),
        (lambda: b.pins_of(_item(pins=("mock_metla",))), "pins_backend: Unknown backend 'mock_metla'"),
        (lambda: b.pins_of(_empty("pins_backend")), "pins_backend needs"),
        (lambda: _warm_workers.tested_tool_keys(_item(tools=("mock-mps-tool-rnu",))), "tests_tool: Unknown tool"),
        (lambda: _warm_workers.tested_tool_keys(_empty("tests_tool")), "tests_tool needs"),
        (lambda: b.backend_runs(_item(uses_env=False, pins=(MOCK_METAL,)), None), "mark it uses_env too"),
    ],
)
def test_a_misused_option_or_marker_is_a_usage_error(select, match: str) -> None:
    with pytest.raises(pytest.UsageError, match=match):
        select()


# ── Which tests --tool and --toolkit keep ────────────────────────────────────


@pytest.mark.parametrize(
    ("item", "tools", "toolkits", "expected"),
    [
        # A test of a tool belongs to it and to its toolkit
        (_item(tools=(_RUN,)), {_RUN}, None, True),
        (_item(tools=(_RUN,)), {_PAIR}, None, False),
        (_item(tools=(_RUN,)), None, {"mock_mps_tool"}, True),
        (_item(tools=(_RUN,)), None, {"mock_cpu_tool"}, False),
        (_item(tools=(_RUN,)), {_CPU}, {"mock_mps_tool"}, True),
        # A test of a toolkit but no one tool belongs to the toolkit only
        (_item(env_check=True), {_RUN}, None, False),
        (_item(env_check=True), None, {"mock_mps_tool"}, True),
        # A benchmark belongs to the tool its marker names
        (_item(benchmark=_PAIR, uses_env=False), {_PAIR}, None, True),
        # A test of neither belongs to none
        (_item(), None, {"mock_mps_tool"}, False),
    ],
)
def test_belongs(item, tools, toolkits, expected: bool) -> None:
    assert b.belongs(item, tools and frozenset(tools), toolkits and frozenset(toolkits)) is expected


# ── What each test runs ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("item", "requested", "expected"),
    [
        # A test that runs no tool env is never selected by --backend, and untouched without it
        (_item(tools=(_RUN,), uses_env=False), MOCK_METAL, []),
        (_item(tools=(_RUN,), uses_env=False), None, []),
        # Without --backend every env test gets an entry for the guard, its pins allowed
        (_item(tools=(_RUN,)), None, [b.BackendRun(None, frozenset())]),
        (_item(pins=(MOCK_METAL,)), None, [b.BackendRun(None, frozenset({MOCK_METAL}))]),
        # --backend NAME keeps the tests of tools that implement it, and the tests that pin it
        (_item(tools=(_RUN,)), MOCK_METAL, [b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL}))]),
        (_item(tools=(_CPU,)), MOCK_METAL, []),
        (_item(tools=(_CPU,)), REFERENCE, [b.BackendRun(REFERENCE, frozenset({REFERENCE}))]),
        (_item(), MOCK_METAL, []),
        (_item(), REFERENCE, [b.BackendRun(REFERENCE, frozenset({REFERENCE}))]),
        (_item(tools=(_RUN,), pins=(REFERENCE,)), MOCK_METAL, []),
        (_item(tools=(_RUN,), pins=(REFERENCE, MOCK_METAL)), MOCK_METAL, [b.BackendRun(MOCK_METAL, _BOTH)]),
        # --backend all copies an unmarked test per backend, and runs a pinned one once
        (
            _item(tools=(_RUN,)),
            b.ALL,
            [
                b.BackendRun(REFERENCE, frozenset({REFERENCE}), suffix=REFERENCE),
                b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL}), suffix=MOCK_METAL),
            ],
        ),
        (_item(tools=(_CPU,)), b.ALL, [b.BackendRun(REFERENCE, frozenset({REFERENCE}))]),
        (_item(), b.ALL, [b.BackendRun(REFERENCE, frozenset({REFERENCE}))]),
        (
            _item(tools=(_RUN,), pins=(MOCK_METAL,)),
            b.ALL,
            [b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL}))],
        ),
        (_item(tools=(_RUN,), pins=(REFERENCE, MOCK_METAL)), b.ALL, [b.BackendRun(None, _BOTH)]),
        # A test of a toolkit but no one tool runs the backends of the toolkit's tools
        (_item(env_check=True), MOCK_METAL, [b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL}))]),
        (
            _item(env_check=True),
            b.ALL,
            [
                b.BackendRun(REFERENCE, frozenset({REFERENCE}), suffix=REFERENCE),
                b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL}), suffix=MOCK_METAL),
            ],
        ),
    ],
)
def test_backend_runs(item, requested: str | None, expected: list[b.BackendRun]) -> None:
    assert b.backend_runs(item, requested) == expected


def test_backend_name_drops_a_tool_without_it_though_its_toolkit_has_it(monkeypatch) -> None:
    monkeypatch.setattr(MockMPSToolPairConfig, "supported_backend_devices", {REFERENCE: {"cpu", "cuda"}})
    assert b.backend_runs(_item(tools=(_PAIR,)), MOCK_METAL) == []
    assert b.backend_runs(_item(tools=(_RUN,)), MOCK_METAL) == [b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL}))]


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_config(benchmark=True), b.ALL),
        (_config(MOCK_METAL, benchmark=True), MOCK_METAL),
        (_config(benchmark=True, use_modal=True), None),
    ],
)
def test_a_local_benchmark_run_runs_every_backend_unless_narrowed(config, expected: str | None) -> None:
    assert b.run_backend(config) == expected


@pytest.mark.parametrize(("backend", "kept"), [(None, True), (b.ALL, True), (MOCK_METAL, False)])
def test_benchmark_mode_keeps_a_benchmark_that_runs_no_tool_env(backend: str | None, kept: bool) -> None:
    """``--backend all`` asks for every backend, so it keeps such a benchmark; naming one narrows to env tests."""
    config, dropped = _config(backend, benchmark=True), []
    config.hook = types.SimpleNamespace(pytest_deselected=lambda **kwargs: dropped.extend(kwargs["items"]))
    item = _item(benchmark=_CPU, uses_env=False)
    items = [item]
    b.select(config, items)
    assert items == ([item] if kept else [])
    assert dropped == ([] if kept else [item])


@pytest.mark.parametrize(
    ("options", "kept"), [({"tool": [_RUN]}, {"run"}), ({"toolkit": ["mock_mps_tool"]}, {"run", "env_check"})]
)
def test_select_applies_tool_and_toolkit(options, kept: set[str]) -> None:
    named = {"run": _item(tools=(_RUN,)), "env_check": _item(env_check=True), "other_toolkit": _item(tools=(_CPU,))}
    config, dropped, items = _config(**options), [], list(named.values())
    config.hook = types.SimpleNamespace(pytest_deselected=lambda **kwargs: dropped.extend(kwargs["items"]))
    b.select(config, items)
    assert items == [item for name, item in named.items() if name in kept]
    assert dropped == [item for name, item in named.items() if name not in kept]


def test_stacked_pins_add_up() -> None:
    """A module's ``pins_backend`` and a test's own both count, as a test pins every backend either lists."""
    marks = [pytest.mark.pins_backend(MOCK_METAL).mark, pytest.mark.pins_backend(REFERENCE).mark]
    item = types.SimpleNamespace(nodeid="t", iter_markers=lambda name: iter(marks if name == "pins_backend" else []))
    assert b.pins_of(item) == _BOTH


def _collect(*args: str) -> str:
    """Collect-only through the suite's own conftest, returning pytest's output."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--co", "-q", "-p", "no:randomly", *args],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PROTO_TOOLS_SKIP_VERSION_HASH_CHECK": "1"},
        timeout=600,
    )
    return result.stdout + result.stderr


def test_the_options_select_and_copy_tests_in_a_real_run() -> None:
    """``--toolkit`` keeps the toolkit's tests and env checks, and ``--backend all`` copies only the unmarked ones."""
    files = ("tests/tool_infra_tests/test_backend_config.py", "tests/tool_infra_tests/test_backend_envs.py")
    output = _collect("--toolkit", "mock_mps_tool", "--backend", "all", *files)
    assert "test_mock_mps_tool_runs_on_the_gpu_kind_this_machine_has[reference]" in output, output
    assert "test_mock_mps_tool_runs_on_the_gpu_kind_this_machine_has[mock_metal]" in output, output
    assert "test_reference_and_mock_metal_workers_run_side_by_side>" in output, output
    assert "side_by_side[" not in output, output
    assert "test_run_in_env_runs_in_the_backend_env_with_its_worker_importable>" in output, output


# ── The guard ────────────────────────────────────────────────────────────────


class _ReferenceOnlyConfig(GPUToolConfig):
    """A tool of a guarded toolkit that does not implement ``mock_metal``."""

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}}


class _UnregisteredConfig(BaseConfig):
    """A config whose tool_key no tool registers, as an ad-hoc test config might have."""

    tool_key: ClassVar[str | None] = "not-a-registered-tool"


@pytest.fixture
def guard(monkeypatch):
    """Install the guard for a fake test with ``run``, under ``--backend requested``."""
    # An Apple silicon Mac: mock_metal's hardware check accepts it, and resolution prefers mock_metal there
    for module in ("proto_tools.tools.testing.mock_mps_tool._backend", "proto_tools.utils.base_config"):
        monkeypatch.setattr(f"{module}.platform_key", lambda: "darwin-arm64")

    def install(
        run: b.BackendRun, requested: str | None, toolkits: frozenset[str] = frozenset(), tool_tier: bool = False
    ) -> types.SimpleNamespace:
        stash = {b.BACKEND_RUN: run, b.TOOLKITS: toolkits, b.TOOL_TIER: tool_tier}
        node = types.SimpleNamespace(nodeid="t", stash=stash, user_properties=[])
        request = types.SimpleNamespace(node=node, config=_config(requested))
        b.install_guard(request, monkeypatch)
        return request

    return install


def test_the_guard_fails_a_backend_the_test_does_not_allow(guard) -> None:
    guard(b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL})), MOCK_METAL)
    with pytest.raises(pytest.fail.Exception, match=r"pins_backend\('mock_metal', 'reference'\)"):
        MockMPSToolConfig(backend=REFERENCE, device="cpu").resolve_execution("cpu", cpu_fallback=False)
    with pytest.raises(pytest.fail.Exception, match="runs backend 'reference'"):
        ToolInstance("mock_mps_tool")
    assert MockMPSToolConfig(device="cpu").resolve_execution("cpu", cpu_fallback=False).backend == MOCK_METAL
    assert ToolInstance("mock_mps_tool", backend=MOCK_METAL).backend == MOCK_METAL


def test_the_guard_lets_an_unknown_backend_name_raise_its_own_error(guard) -> None:
    guard(b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL})), MOCK_METAL, frozenset({"mock_mps_tool"}))
    with pytest.raises(ValueError, match="invalid backend 'typo'"):
        ToolInstance.get("mock_mps_tool", backend="typo")


def test_the_guard_checks_a_cached_instance_too(guard) -> None:
    with ToolInstance.persist_tool("mock_mps_tool"):
        guard(b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL})), MOCK_METAL, frozenset({"mock_mps_tool"}))
        with pytest.raises(pytest.fail.Exception, match="runs backend 'reference'"):
            ToolInstance.get("mock_mps_tool")


def test_the_guard_skips_a_tool_without_the_backend_and_ignores_other_toolkits(guard, monkeypatch) -> None:
    guard(b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL})), MOCK_METAL)
    # A toolkit without mock_metal, such as an MSA search a predictor runs, resolves as usual
    assert MockCPUToolConfig().resolve_execution("cpu", cpu_fallback=False).backend == REFERENCE
    assert _UnregisteredConfig().resolve_execution("cpu", cpu_fallback=False).backend == REFERENCE
    monkeypatch.setattr(b, "_toolkit_of_config", lambda _config: "mock_mps_tool")
    with pytest.raises(pytest.skip.Exception, match="does not implement backend 'mock_metal'"):
        _ReferenceOnlyConfig(device="cpu").resolve_execution("cpu", cpu_fallback=False)


def test_benchmark_twice_holds_a_worker_on_the_backend_the_test_runs(guard) -> None:
    request = guard(b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL})), MOCK_METAL)
    held = ToolInstance._qualified_name("mock_mps_tool", MOCK_METAL)
    assert benchmark_twice(request, "mock_mps_tool", lambda: held in _active_cache())


def test_in_a_test_of_several_tools_one_without_the_backend_runs_as_usual(guard, monkeypatch) -> None:
    """A workflow's copy on mock_metal runs its tools that have it there, and the rest as usual."""
    guard(b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL})), MOCK_METAL, frozenset({"mock_mps_tool"}), tool_tier=True)
    monkeypatch.setattr(b, "_toolkit_of_config", lambda _config: "mock_mps_tool")
    execution = _ReferenceOnlyConfig(device="cpu").resolve_execution("cpu", cpu_fallback=False)
    assert execution.backend == REFERENCE
    assert ToolInstance.get("mock_mps_tool", backend=REFERENCE).backend == REFERENCE


def test_the_guard_leaves_a_nested_call_into_another_toolkit_alone(guard, monkeypatch) -> None:
    """A toolkit sharing the backend is still not the test's: its calls ignore the copy's PROTO_BACKEND."""
    # mock_metal runs on mps only, so a strict PROTO_BACKEND=mock_metal would refuse this cpu call
    tables = {REFERENCE: {"cpu"}, MOCK_METAL: {"mps"}}
    monkeypatch.setattr(MockCPUToolConfig, "supported_backend_devices", tables)
    guard(b.BackendRun(MOCK_METAL, frozenset({MOCK_METAL})), MOCK_METAL, frozenset({"mock_mps_tool"}))
    assert MockCPUToolConfig().resolve_execution("cpu", cpu_fallback=False).backend == REFERENCE


def test_a_test_running_its_own_pins_ignores_an_exported_backend(guard, monkeypatch) -> None:
    """Under --backend all, a test pinning several backends resolves its unset calls as usual."""
    monkeypatch.setenv(BACKEND_ENV_VAR, REFERENCE)
    guard(b.BackendRun(None, _BOTH), b.ALL, frozenset({"mock_mps_tool"}))
    # mock_metal is what an unset call resolves to on this (faked Apple silicon) machine
    assert MockMPSToolConfig(device="cpu").resolve_execution("cpu", cpu_fallback=False).backend == MOCK_METAL


def test_without_backend_the_guard_checks_only_explicit_pins(guard) -> None:
    guard(b.BackendRun(None, frozenset()), None)
    assert MockMPSToolConfig(backend=REFERENCE, device="cpu").resolve_execution("cpu", cpu_fallback=False)
    assert ToolInstance("mock_mps_tool", backend=MOCK_METAL).backend == MOCK_METAL
    with pytest.raises(pytest.fail.Exception, match=r"pins_backend\('mock_metal'\)"):
        MockMPSToolConfig(backend=MOCK_METAL, device="cpu").resolve_execution("cpu", cpu_fallback=False)


def test_without_backend_the_guard_leaves_a_pin_in_a_nested_call_alone(guard) -> None:
    """A pin in another toolkit's call, as a nested call makes, is not the test's to check."""
    guard(b.BackendRun(None, frozenset()), None, frozenset({"mock_cpu_tool"}))
    assert MockMPSToolConfig(backend=MOCK_METAL, device="cpu").resolve_execution("cpu", cpu_fallback=False)


@pytest.mark.parametrize("param", [None, "a"])
def test_a_copy_carries_its_backend_in_its_node_id(request, param: str | None) -> None:
    """A copy's node ID carries its backend; pytest 9.2 builds node IDs from the callspec, not the name."""
    if param is None:
        item = pytest.Function.from_parent(request.node.parent, name=request.node.originalname)
    else:
        item = request.node
    copy = b._copy(item, MOCK_METAL)
    expected = f"{item.originalname}[{MOCK_METAL}]" if param is None else f"{item.originalname}[{param}-{MOCK_METAL}]"
    assert copy.name == expected
    assert copy.nodeid == f"{item.nodeid.split('[')[0]}[{expected.split('[', 1)[1]}"
