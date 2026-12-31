"""tests/_metric_ranges.py.

Fail a test that really ran a tool whose metrics break their declared spec.

Every tool run that finishes, on this machine or on Modal, passes through one function in
``tool_registry``. This module checks the outputs there, including those of a tool called by another
tool, so no test has to ask for it. Only ``uses_env`` tests (every ``uses_gpu`` test is one) and
benchmarks are checked: other tests fake their outputs, often with made-up scores. ``conftest.py``
registers this module as a plugin.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import pytest

from proto_tools.tools import tool_registry
from tests._gpu_refusals import builds_env
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

PLUGIN_NAME = "metric_ranges"

_finish_run = tool_registry._post_dispatch_cache_and_expand
_violations: list[str] = []


def _checked_finish_run(key: str, *args: Any, **kwargs: Any) -> Any:
    """Finish a run as usual, noting any metric that breaks its spec."""
    result = _finish_run(key, *args, **kwargs)
    try:
        assert_metrics_in_spec(result)
    except AssertionError as exc:
        # Raised only once the test ends: here the tool wrapper would treat it as the tool failing.
        _violations.append(f"{key}: {exc}")
    return result


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, object, object]:
    """Check every tool run of a test that can build a tool env, its fixtures included."""
    _violations.clear()
    if not builds_env(item):
        return (yield)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tool_registry, "_post_dispatch_cache_and_expand", _checked_finish_run)
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    """Fail a test that otherwise passed if a metric broke its spec."""
    yield
    if _violations:
        pytest.fail("metrics outside their declared spec:\n" + "\n".join(dict.fromkeys(_violations)), pytrace=False)
