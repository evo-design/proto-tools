"""tests/tool_infra_tests/test_env_report.py.

Auto-discovered environment report smoke tests.

One test per standalone tool directory and backend with its own environment: ``reference`` for
``standalone/``, and each backend with a ``standalone_<backend>/`` folder. Tools in the same
directory share each environment, so testing one proves the env works. Each test pins its backend.
Only runs with ``pytest --env-report``; deselected during normal test runs.
"""

from pathlib import Path

import pytest

from proto_tools.backends import backend_names, platform_key, standalone_dir_name
from proto_tools.tools.tool_registry import ToolRegistry, ToolSpec
from proto_tools.utils.platforms import read_platforms, toolkit_platforms_dir
from proto_tools.utils.tool_instance import ToolInstance
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.pytest_helpers import (
    SKIP_CI_TOOLKITS,
    build_inputs_and_config,
    parse_min_gpu_count,
)

_TOOLS_DIR = Path(__file__).resolve().parent.parent.parent / "proto_tools" / "tools"


# ============================================================================
# Parametrization
# ============================================================================
def _tool_dir_id(tool_dir: Path) -> str:
    """Return a stable ``category/toolkit`` identifier for failure messages."""
    rel = tool_dir.relative_to(_TOOLS_DIR)
    return f"{rel.parts[0]}/{rel.parts[1]}"


def _env_backends(tool_dir: Path) -> list[str]:
    """Return the backends with their own environment in ``tool_dir``, ``reference`` first."""
    return [name for name in backend_names() if (tool_dir / standalone_dir_name(name)).is_dir()]


def _gpus_needed(spec: ToolSpec) -> int:
    """Return how many GPUs a tool needs, 0 for a CPU tool."""
    return parse_min_gpu_count(spec.device_count) if spec.uses_gpu else 0


def _build_tool_params() -> list:
    """Build pytest parametrize params from ToolRegistry.

    One test per standalone tool directory and backend with its own environment there. Tools
    sharing a directory share each environment, so only one tool whose config lists the backend
    is tested: the one needing the fewest GPUs, then the first by key.

    Marks applied per-param:
    - ``include_in_env_report(tool=..., category=..., backend=...)`` for report collection
    - ``uses_gpu`` / ``uses_gpu(n)`` based on device_count
    - ``skip`` with the toolkit's reason where its ``platforms.yaml`` marks this platform incompatible.
      The report tries unverified platforms, but an incompatible one cannot work.
    """
    specs_by_dir: dict[Path, list[ToolSpec]] = {}
    for spec in sorted(ToolRegistry.list_all(), key=lambda s: (_gpus_needed(s), s.key)):
        if spec.has_standalone_env and spec.example_input is not None:
            specs_by_dir.setdefault(spec.source_file.parent, []).append(spec)

    params = []
    for tool_dir, specs in specs_by_dir.items():
        for backend in _env_backends(tool_dir):
            spec = next((s for s in specs if backend in s.config_model.supported_backend_devices), None)
            if spec is None:
                continue

            marks = [
                pytest.mark.include_in_env_report(tool=spec.key, category=spec.category, backend=backend),
                pytest.mark.uses_env,
            ]
            if spec.uses_gpu:
                marks.append(pytest.mark.uses_gpu(_gpus_needed(spec)))
            if tool_dir.name in SKIP_CI_TOOLKITS:
                marks.append(pytest.mark.skip_ci)
            platforms_dir = toolkit_platforms_dir(tool_dir.name, backend)
            here = platform_key()
            if platforms_dir is not None and (reason := read_platforms(platforms_dir).incompatible.get(here)):
                marks.append(pytest.mark.skip(reason=f"{tool_dir.name} is incompatible with {here}: {reason}"))

            params.append(pytest.param(spec, backend, id=f"{spec.key}-{backend}", marks=marks))

    return params


def test_env_report_params_cover_every_standalone_tool_dir() -> None:
    """Every registered standalone tool directory has one env-report smoke test per backend folder."""
    params = _build_tool_params()
    covered_pairs = {(spec.source_file.parent, backend) for spec, backend in (param.values for param in params)}
    standalone_dirs = {spec.source_file.parent for spec in ToolRegistry.list_all() if spec.has_standalone_env}
    worker_dirs = set(ToolInstance._get_tool_dirs().values())

    unregistered_dirs = worker_dirs - standalone_dirs
    assert not unregistered_dirs, "standalone tool dir(s) with no registered ToolSpec: " + "; ".join(
        _tool_dir_id(tool_dir) for tool_dir in sorted(unregistered_dirs)
    )

    expected_pairs = {(tool_dir, backend) for tool_dir in standalone_dirs for backend in _env_backends(tool_dir)}
    missing = sorted(f"{_tool_dir_id(tool_dir)} ({backend})" for tool_dir, backend in expected_pairs - covered_pairs)
    assert not missing, (
        "env-report is missing standalone tool dir(s) and backend(s), each needing a tool with an example "
        f"that lists the backend: {missing}"
    )

    extra = sorted(f"{_tool_dir_id(tool_dir)} ({backend})" for tool_dir, backend in covered_pairs - expected_pairs)
    assert not extra, f"env-report selected non-standalone dir(s) or backend(s): {extra}"


@pytest.mark.parametrize(
    ("platform", "skipped"), [("linux-aarch64", True), ("linux-x86_64", False)], ids=["incompatible", "verified"]
)
def test_a_row_skips_on_a_platform_its_toolkit_marks_incompatible(monkeypatch, platform, skipped) -> None:
    """--env-report tries unverified platforms, but one marked incompatible cannot work, so its row skips with why."""
    monkeypatch.setattr(f"{__name__}.platform_key", lambda: platform)
    (param,) = [param for param in _build_tool_params() if param.id == "crispr-tracr-rna-reference"]
    reasons = [mark.kwargs["reason"] for mark in param.marks if mark.name == "skip"]
    assert (reasons and "vmatch" in reasons[0]) if skipped else not reasons


# ============================================================================
# Test
# ============================================================================
@pytest.mark.parametrize(("spec", "backend"), _build_tool_params())
def test_tool_env_report(spec: ToolSpec, backend: str, tmp_path):
    """Smoke-test one tool on one backend: build its env, run example_input, verify success."""
    inputs, config = build_inputs_and_config(spec, tmp_path, {"verbose": True, "backend": backend})

    result = spec.function(inputs, config)
    assert result.success, f"Tool {spec.key} failed on backend {backend!r}: {result.errors}"
    assert result.backend == backend, f"Tool {spec.key} ran on backend {result.backend!r}, not {backend!r}"
    assert_metrics_in_spec(result)
