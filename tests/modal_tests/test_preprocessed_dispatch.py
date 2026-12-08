"""The caller's side of a preprocessed call: one CPU call, then a wait on the GPU call it started.

Offline: every Modal lookup is replaced, so these check what the client asks for and how it reads
each answer, not Modal.
"""

from __future__ import annotations

from typing import Any

import pytest

from proto_tools.modal import client as client_module
from proto_tools.modal.client import (
    HandoffLostError,
    PreprocessCancelledError,
    PreprocessCrashedError,
    PreprocessFailedError,
    ToolNotDeployedError,
    dispatch_preprocessed_to_modal,
)
from proto_tools.modal.handoff import HANDOFF, outcome
from proto_tools.tools import ToolRegistry
from proto_tools.utils.base_config import INTERNAL_STATE_KEY

TOOL_KEY = "boltz2-prediction"
RESULT = {"structures": []}


class _Workspace:
    """What the fake workspace holds and what the client asked of it."""

    def __init__(self) -> None:
        self.deployed = {"Boltz2Service", "PreprocessService"}
        self.handed: dict[str, Any] = {HANDOFF: {"gpu_call_id": "fc-gpu", "at": 1.0}}
        self.remote: list[tuple[str, dict[str, Any]]] = []
        self.fetched: list[tuple[str, Any]] = []


@pytest.fixture
def workspace(monkeypatch):
    import modal

    state = _Workspace()

    class _Service:
        def __init__(self, name: str) -> None:
            self.name = name

        def __call__(self) -> _Service:
            return self

        def hydrate(self) -> None:
            if self.name not in state.deployed:
                raise modal.exception.NotFoundError(f"{self.name} not found")

        def with_options(self, **_kwargs: Any) -> _Service:
            return self

        def __getattr__(self, _method: str) -> Any:
            service = self.name

            class _Method:
                @staticmethod
                def remote(**kwargs: Any) -> dict[str, Any]:
                    state.remote.append((service, kwargs))
                    return state.handed if service == "PreprocessService" else RESULT

            return _Method

    class _Call:
        def __init__(self, call_id: str, client: Any) -> None:
            state.fetched.append((call_id, client))

        @staticmethod
        def get() -> dict[str, Any]:
            return RESULT

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test")
    monkeypatch.setattr(modal.Cls, "from_name", staticmethod(lambda _app, name, **_k: _Service(name)))
    monkeypatch.setattr(
        modal.FunctionCall, "from_id", staticmethod(lambda call_id, client=None: _Call(call_id, client))
    )
    monkeypatch.setattr(client_module, "_warn_once_on_drift", lambda *_a, **_k: None)
    monkeypatch.setattr(client_module, "_validated_output", lambda _key, result: result)
    return state


def _call(client: Any = None) -> Any:
    spec = ToolRegistry.get(TOOL_KEY)
    inputs = spec.example_input().model_copy(update={"msas": None})
    return dispatch_preprocessed_to_modal(TOOL_KEY, inputs, spec.config_model(), environment="dev", client=client)


def test_the_cpu_stage_is_called_once_and_the_result_is_the_gpu_calls(workspace):
    client = object()

    assert _call(client) == RESULT

    [(service, sent)] = workspace.remote
    assert service == "PreprocessService"
    assert sent["tool_key"] == TOOL_KEY
    assert sent["target"] == {
        "app": "proto-tools-boltz2",
        "service": "Boltz2Service",
        "method": "predict",
        "scaledown_window": None,
    }
    assert sent["config_dict"][INTERNAL_STATE_KEY]["preprocess_completed"] is False
    assert workspace.fetched == [("fc-gpu", client)]


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("cancelled", PreprocessCancelledError),
        ("crashed", PreprocessCrashedError),
        ("spawn_unknown", HandoffLostError),
        ("preprocess_failed", PreprocessFailedError),
    ],
)
def test_each_outcome_raises_its_own_error_without_waiting_on_a_gpu_call(workspace, kind, error):
    workspace.handed = outcome(kind, "why")

    with pytest.raises(error, match="why"):
        _call()
    assert not workspace.fetched


def test_a_failed_preprocess_is_a_tool_failure_not_a_setup_failure():
    assert not issubclass(PreprocessFailedError, client_module.ModalDispatchError)
    assert issubclass(HandoffLostError, client_module.ModalDispatchError)


def test_a_missing_gpu_app_fails_before_any_search(workspace):
    workspace.deployed.discard("Boltz2Service")

    with pytest.raises(ToolNotDeployedError):
        _call()
    assert not workspace.remote


def test_without_the_preprocess_service_the_gpu_call_preprocesses_itself(workspace):
    workspace.deployed.discard("PreprocessService")

    assert _call() == RESULT

    [(service, sent)] = workspace.remote
    assert service == "Boltz2Service"
    assert set(sent) == {"input_dict", "config_dict"}
    assert not workspace.fetched


def test_a_gpu_call_that_found_its_run_cancelled_is_never_validated_as_output():
    from proto_tools.modal.client import _validated_output

    with pytest.raises(PreprocessCancelledError):
        _validated_output(TOOL_KEY, outcome("cancelled", "cancelled before the GPU stage started"))
