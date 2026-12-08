"""Both containers of a preprocessed call: the CPU stage that searches, and the GPU call it starts.

Offline: Modal's call id, Dict and class lookup are replaced, and the MSA search is faked, so the
real ``preprocess`` of a real tool runs without a network.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from proto_tools.modal import handoff
from proto_tools.modal import utils as modal_utils
from proto_tools.modal.handoff import HANDOFF, OUTCOME
from proto_tools.modal.hooks import CallContext, clear_hooks, register_call_middleware
from proto_tools.tools import ToolRegistry
from proto_tools.utils.base_config import INTERNAL_STATE_KEY
from tests.modal_tests.helpers import MSA_SEARCH, FakeDict, FakeMSASearch

TOOL_KEY = "boltz2-prediction"
K = "fc-cpu"
TARGET = {"app": "proto-tools-boltz2", "service": "Boltz2Service", "method": "predict"}


class _Modal:
    """The Modal objects one CPU stage touches, with what it did to them."""

    def __init__(self) -> None:
        self.store = FakeDict()
        self.spawned: list[dict[str, Any]] = []
        self.search = FakeMSASearch()


@pytest.fixture
def fake_modal(monkeypatch):
    import modal

    state = _Modal()

    class _Call:
        object_id = "fc-gpu"

        @staticmethod
        def cancel() -> None:
            return None

    class _Method:
        @staticmethod
        def spawn(**kwargs: Any) -> _Call:
            state.spawned.append(kwargs)
            return _Call()

    class _Service:
        def __call__(self) -> _Service:
            return self

        def __getattr__(self, _name: str) -> type[_Method]:
            return _Method

    monkeypatch.setattr(modal, "current_function_call_id", lambda: K)
    monkeypatch.setattr(modal.Dict, "from_name", staticmethod(lambda *_a, **_k: state.store))
    monkeypatch.setattr(modal.Cls, "from_name", staticmethod(lambda *_a, **_k: _Service()))
    monkeypatch.setattr(MSA_SEARCH, state.search)
    monkeypatch.delenv("PROTO_IS_HOSTED_ENV", raising=False)
    return state


@pytest.fixture
def middleware():
    """A registered middleware recording each call's context and result."""
    seen: list[tuple[CallContext, dict[str, Any]]] = []

    def record(context: CallContext, next_step: Any) -> dict[str, Any]:
        result = next_step()
        seen.append((context, result))
        return result

    clear_hooks()
    register_call_middleware(record)
    yield seen
    clear_hooks()


def _payload() -> tuple[dict[str, Any], dict[str, Any]]:
    spec = ToolRegistry.get(TOOL_KEY)
    inputs = spec.example_input().model_copy(update={"msas": None})
    config = spec.config_model()
    config._progress_level = 10
    return inputs.model_dump(mode="json"), config.to_transport_dict()


def test_the_gpu_call_receives_the_callers_payload_with_only_the_msas_replaced(fake_modal):
    input_dict, config_dict = _payload()
    sent = copy.deepcopy((input_dict, config_dict))

    result = modal_utils.run_preprocess_call(TOOL_KEY, input_dict, config_dict, TARGET)

    assert result[HANDOFF]["gpu_call_id"] == "fc-gpu"
    assert (input_dict, config_dict) == sent, "the caller's mappings are never modified"
    [spawned] = fake_modal.spawned
    assert fake_modal.search.calls == 1
    assert spawned["input_dict"]["msas"] is not None
    assert {k: v for k, v in spawned["input_dict"].items() if k != "msas"} == {
        k: v for k, v in input_dict.items() if k != "msas"
    }
    internal = spawned["config_dict"][INTERNAL_STATE_KEY]
    assert internal == {**config_dict[INTERNAL_STATE_KEY], "preprocess_completed": True, "handoff": K}
    assert {k: v for k, v in spawned["config_dict"].items() if k != INTERNAL_STATE_KEY} == {
        k: v for k, v in config_dict.items() if k != INTERNAL_STATE_KEY
    }


def test_payload_hooks_see_copies_so_the_gpu_call_runs_them_on_the_original(fake_modal, monkeypatch):
    seen: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def hook(input_dict: dict[str, Any], config_dict: dict[str, Any]) -> None:
        config_dict["verbose"] = 2
        seen.append((input_dict, config_dict))

    monkeypatch.setattr(modal_utils, "apply_payload_hooks", hook)
    input_dict, config_dict = _payload()

    modal_utils.run_preprocess_call(TOOL_KEY, input_dict, config_dict, TARGET)

    assert len(seen) == 1
    assert seen[0][0] is not input_dict and seen[0][1] is not config_dict
    assert fake_modal.spawned[0]["config_dict"]["verbose"] == config_dict["verbose"] != 2


def test_a_failed_search_ends_the_call_without_starting_the_gpu(fake_modal):
    fake_modal.search.success = False

    result = modal_utils.run_preprocess_call(TOOL_KEY, *_payload(), TARGET)

    assert result[OUTCOME]["kind"] == "preprocess_failed"
    assert "refused the search" in result[OUTCOME]["message"]
    assert not fake_modal.spawned


def test_an_attempt_past_the_cap_reports_a_crash_without_searching(fake_modal):
    fake_modal.store[f"{K}:attempts"] = handoff.MAX_ATTEMPTS

    result = modal_utils.run_preprocess_call(TOOL_KEY, *_payload(), TARGET)

    assert result[OUTCOME]["kind"] == "crashed"
    assert fake_modal.search.calls == 0
    assert not fake_modal.spawned


def test_an_attempt_within_the_cap_preprocesses(fake_modal):
    fake_modal.store[f"{K}:attempts"] = handoff.MAX_ATTEMPTS - 1

    result = modal_utils.run_preprocess_call(TOOL_KEY, *_payload(), TARGET)

    assert HANDOFF in result
    assert fake_modal.search.calls == 1


def test_a_rerun_after_the_claim_adopts_without_preprocessing(fake_modal):
    fake_modal.store[K] = "starting"
    fake_modal.store[f"{K}:gpu"] = {"gpu_call_id": "fc-earlier", "at": 1.0}
    fake_modal.store[f"{K}:attempts"] = 5

    result = modal_utils.run_preprocess_call(TOOL_KEY, *_payload(), TARGET)

    assert result == {HANDOFF: {"gpu_call_id": "fc-earlier", "at": 1.0}}
    assert fake_modal.search.calls == 0
    assert not fake_modal.spawned


def _hand_off(_state: _Modal) -> None:
    return None


def _adopt(state: _Modal) -> None:
    state.store[K] = "starting"
    state.store[f"{K}:gpu"] = {"gpu_call_id": "fc-earlier", "at": 1.0}


def _over_the_cap(state: _Modal) -> None:
    state.store[f"{K}:attempts"] = handoff.MAX_ATTEMPTS


def _search_fails(state: _Modal) -> None:
    state.search.success = False


@pytest.mark.parametrize("arrange", [_hand_off, _adopt, _over_the_cap, _search_fails])
def test_middleware_wraps_every_exit_once_as_the_preprocess_stage(fake_modal, middleware, arrange):
    arrange(fake_modal)

    result = modal_utils.run_preprocess_call(TOOL_KEY, *_payload(), TARGET)

    [(context, seen)] = middleware
    assert (context.stage, context.call_id, context.tool_key) == ("preprocess", K, TOOL_KEY)
    assert seen is result


@pytest.mark.parametrize("arrange", [_adopt, _over_the_cap])
def test_a_call_that_never_preprocesses_never_stages_uploads(fake_modal, monkeypatch, arrange):
    arrange(fake_modal)
    hooked: list[Any] = []
    monkeypatch.setattr(modal_utils, "apply_payload_hooks", lambda *args: hooked.append(args))

    modal_utils.run_preprocess_call(TOOL_KEY, *_payload(), TARGET)

    assert not hooked


def test_the_search_ticket_is_resumable_under_the_call(fake_modal, monkeypatch):
    from proto_tools.utils.resumable import current_store

    stores: list[Any] = []

    def search(inputs: Any, config: Any) -> Any:
        stores.append(current_store())
        return FakeMSASearch()(inputs, config)

    monkeypatch.setattr(MSA_SEARCH, search)
    modal_utils.run_preprocess_call(TOOL_KEY, *_payload(), TARGET)

    [store] = stores
    store.set("ticket", "abc")
    assert fake_modal.store[f"{K}:ticket:ticket"] == "abc"


# ── the GPU call ─────────────────────────────────────────────────────────────


def _gpu_config(fake_modal: _Modal) -> Any:
    """The config the GPU call rebuilds from the CPU stage's payload."""
    input_dict, config_dict = _payload()
    modal_utils.run_preprocess_call(TOOL_KEY, input_dict, config_dict, TARGET)
    return ToolRegistry.get(TOOL_KEY).config_model(**fake_modal.spawned[0]["config_dict"])


def test_the_gpu_call_skips_preprocessing_and_knows_its_hand_off(fake_modal):
    config = _gpu_config(fake_modal)

    assert config._preprocess_completed
    assert config._handoff_key == K
    assert INTERNAL_STATE_KEY not in config.model_dump()
    assert "handoff" not in config.to_transport_dict()[INTERNAL_STATE_KEY]


def test_the_gpu_call_runs_when_not_cancelled(fake_modal, monkeypatch):
    import modal

    config = _gpu_config(fake_modal)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-gpu")
    ran: list[Any] = []
    monkeypatch.setattr(modal_utils, "apply_tool_envelope", lambda _fn, *args, **_k: ran.append(args) or {"ok": 1})

    assert modal_utils.dispatch_tool_call(lambda *_a: None, None, config) == {"ok": 1}
    assert ran


def test_the_gpu_call_reports_under_the_preprocessing_call_id(fake_modal, middleware, monkeypatch):
    import modal

    config = _gpu_config(fake_modal)
    middleware.clear()
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-gpu")
    monkeypatch.setattr(modal_utils, "apply_tool_envelope", lambda *_a, **_k: {"ok": 1})

    modal_utils.dispatch_tool_call(lambda *_a: None, None, config)

    [(context, _)] = middleware
    assert (context.stage, context.call_id) == ("run", K)


def test_the_gpu_call_exits_on_a_cancelled_run(fake_modal, middleware, monkeypatch):
    import modal

    config = _gpu_config(fake_modal)
    handoff.cancel(fake_modal.store, K, cancel_cpu=lambda: None, cancel_gpu=lambda _id: None)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-gpu")
    ran: list[Any] = []
    monkeypatch.setattr(modal_utils, "apply_tool_envelope", lambda *_a, **_k: ran.append(1) or {})

    middleware.clear()
    result = modal_utils.dispatch_tool_call(lambda *_a: None, None, config)

    assert result[OUTCOME]["kind"] == "cancelled"
    assert not ran
    assert [seen for _, seen in middleware] == [result], "a refused call still passes through middleware"
