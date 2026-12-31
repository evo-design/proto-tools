"""Tests for the automatic check that a real tool run keeps its metrics within their declared spec."""

import pytest

_INNER_TESTS = """
import pytest
from pydantic import BaseModel

from proto_tools.tools import tool_registry
from proto_tools.utils.canonical_metrics import confidence_metric
from proto_tools.utils.tool_io import Metrics


class ScoreMetrics(Metrics):
    score: float | None = confidence_metric("A score.")


class ScoreOutput(BaseModel):
    metrics: ScoreMetrics


def finish_run(score):
    output = ScoreOutput(metrics=ScoreMetrics(score=score))
    tool_registry._post_dispatch_cache_and_expand("mock-score", None, False, False, output, None, None, None, None)


@pytest.fixture(scope="module")
def run_in_setup():
    finish_run(87.0)


@pytest.mark.uses_env
def test_env_out_of_range():
    finish_run(87.0)


@pytest.mark.uses_env
def test_env_in_range():
    finish_run(0.87)


@pytest.mark.benchmark("mock-score")
def test_benchmark_out_of_range():
    finish_run(87.0)


@pytest.mark.uses_env
def test_fixture_out_of_range(run_in_setup):
    pass


def test_faked_out_of_range():
    finish_run(87.0)
"""


def test_only_real_runs_are_checked(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_inner=_INNER_TESTS)
    result = pytester.runpytest("-p", "tests._metric_ranges", "-p", "no:randomly", "-v")
    result.stdout.fnmatch_lines_random(
        [
            "*test_env_out_of_range FAILED*",
            "*test_env_in_range PASSED*",
            "*test_benchmark_out_of_range FAILED*",
            "*test_fixture_out_of_range FAILED*",
            "*test_faked_out_of_range PASSED*",
            "mock-score: Metric 'score'=87.0 above declared max 1.0",
        ]
    )
