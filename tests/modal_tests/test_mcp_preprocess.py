"""The MCP's direct-Modal path preprocesses ahead of the GPU only for calls that would search.

Offline: the dispatch functions and ``deploy_app`` are replaced.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from proto_tools.mcp import tools as impl
from proto_tools.tools import ToolRegistry

TOOL_KEY = "boltz2-prediction"


@pytest.fixture
def routes(monkeypatch):
    from proto_tools.modal import client

    taken: list[str] = []

    def route(name: str) -> Any:
        def dispatch(*_args: Any, **_kwargs: Any) -> Any:
            taken.append(name)
            raise RuntimeError("dispatched")

        return dispatch

    monkeypatch.setattr(client, "dispatch_to_modal", route("direct"))
    monkeypatch.setattr(client, "dispatch_preprocessed_to_modal", route("preprocessed"))
    return taken


def _inputs() -> dict[str, Any]:
    return ToolRegistry.get_example_input(TOOL_KEY).model_copy(update={"msas": None}).model_dump(mode="json")


def test_a_call_that_searches_msas_preprocesses_ahead_of_the_gpu(routes):
    impl.run_tool(TOOL_KEY, inputs=_inputs(), device="modal")
    assert routes == ["preprocessed"]


def test_a_call_that_does_not_search_goes_straight_to_the_gpu(routes):
    impl.run_tool(TOOL_KEY, inputs=_inputs(), config={"use_msa": False}, device="modal")
    impl.run_tool("esm2-embedding", inputs=ToolRegistry.get_example_input("esm2-embedding").model_dump(mode="json"))
    assert routes == ["direct", "direct"]


class _Deploys:
    def __init__(self, *, failing: set[str] | None = None) -> None:
        self.apps: list[str] = []
        self.failing = failing or set()

    def __call__(self, app: str, *_args: Any, **_kwargs: Any) -> bool:
        self.apps.append(app)
        return app not in self.failing


def _deploy(monkeypatch: pytest.MonkeyPatch, tool_key: str, deploys: _Deploys, *, present: bool) -> dict[str, Any]:
    monkeypatch.setattr("proto_tools.modal.deploy.deploy_app", deploys)
    monkeypatch.setattr(impl, "_preprocess_service_deployed", lambda *_a: present)

    async def report(_phase: str) -> None:
        return None

    return asyncio.run(impl.deploy_tool(tool_key, "some-env", report))


def test_deploying_a_searching_tool_also_deploys_the_preprocess_service(monkeypatch):
    deploys = _Deploys()
    out = _deploy(monkeypatch, TOOL_KEY, deploys, present=False)
    assert out["ok"] is True and "warning" not in out
    assert deploys.apps == ["proto-tools-boltz2", "proto-tools-in-process"]


def test_an_existing_preprocess_service_is_not_redeployed(monkeypatch):
    deploys = _Deploys()
    _deploy(monkeypatch, TOOL_KEY, deploys, present=True)
    assert deploys.apps == ["proto-tools-boltz2"]


def test_a_failed_preprocess_service_deploy_leaves_the_tool_working(monkeypatch):
    deploys = _Deploys(failing={"proto-tools-in-process"})
    out = _deploy(monkeypatch, TOOL_KEY, deploys, present=False)
    assert out["ok"] is True
    assert "proto-tools-in-process" in out["warning"]


def test_a_tool_that_never_searches_deploys_alone(monkeypatch):
    deploys = _Deploys()
    _deploy(monkeypatch, "tmalign-alignment", deploys, present=False)
    assert deploys.apps == ["proto-tools-tmalign"]
