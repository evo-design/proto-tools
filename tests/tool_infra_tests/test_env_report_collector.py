"""Tests for how ``--env-report`` keeps one row per tool and backend."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from tests.conftest import EnvReportCollector, ToolTestResult, skip_reason

_TOOL = "mock-mps-tool-run"


def _result(backend: str, status: str, error_message: str | None = None) -> ToolTestResult:
    return ToolTestResult(
        tool_key=_TOOL,
        category="testing",
        test_name=f"test_tool_env_report[{_TOOL}-{backend}]",
        status=status,
        duration_seconds=1.0,
        uses_gpu=True,
        env_path=None,
        env_status="success",
        error_message=error_message,
        backend=backend,
    )


def test_a_filtered_run_replaces_only_the_backends_it_reran(tmp_path: Path) -> None:
    """A row written before reports named backends loads as ``reference``; other backends' rows survive."""
    legacy = {key: value for key, value in asdict(_result("reference", "passed")).items() if key != "backend"}
    report = tmp_path / "report.md"
    report.write_text(
        EnvReportCollector._serialize_embedded_data([_result("mock_metal", "passed")]).replace(
            "[\n", "[\n" + json.dumps(legacy) + ",\n", 1
        )
    )

    collector = EnvReportCollector(output_path=report, is_filtered=True)
    collector.results = [_result("reference", "failed")]
    collector.finalize_and_write()

    rows = {(r.tool_key, r.backend): r.status for r in EnvReportCollector._load_embedded_data(report)}
    assert rows == {(_TOOL, "reference"): "failed", (_TOOL, "mock_metal"): "passed"}
    assert f"| `{_TOOL}` | `mock_metal` |" in report.read_text()


def test_skip_reason_drops_the_location_pytest_attaches() -> None:
    """A skip's longrepr is ``(path, line, "Skipped: <msg>")``; the report keeps only ``<msg>``."""
    assert skip_reason(("/x/_gpu_refusals.py", 94, "Skipped: refused on this machine: old driver")) == (
        "refused on this machine: old driver"
    )


def test_the_report_lists_each_skip_with_its_reason_and_each_failure(tmp_path: Path) -> None:
    """Skipped rows get a reason line under Skipped; failed rows get a detail block."""
    report = tmp_path / "report.md"
    collector = EnvReportCollector(output_path=report)
    collector.results = [
        _result("reference", "skipped", "refused on this machine: no cuda"),
        _result("mock_metal", "failed", "boom"),
    ]
    collector.expected_count = 2
    collector.finalize_and_write()

    text = report.read_text()
    assert f"## Skipped\n\n- `{_TOOL}` (`reference`): refused on this machine: no cuda\n" in text
    assert f"### ❌ `{_TOOL}` (`mock_metal`)" in text
