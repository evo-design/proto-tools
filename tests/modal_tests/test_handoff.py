"""The CPU-to-GPU hand-off protocol, against an in-memory stand-in for the Modal Dict.

Modal reruns a crashed input under the same call id, cancelling the CPU call never reaches the GPU
call, and the Dict's ``skip_if_exists`` is first-writer-wins. These tests drive the protocol
through each of those situations with a fake store and spawn, so no Modal is needed.
"""

from __future__ import annotations

from typing import Any

from proto_tools.modal import handoff
from proto_tools.modal.handoff import HANDOFF, OUTCOME
from tests.modal_tests.helpers import FakeDict

K = "fc-cpu"


class _Spawn:
    """Starts a fake GPU call, counting spawns and cancels."""

    def __init__(self, *, error: Exception | None = None, on_spawn: Any = None) -> None:
        self.spawned = 0
        self.cancelled = 0
        self.error = error
        self.on_spawn = on_spawn

    def __call__(self) -> tuple[str, Any]:
        self.spawned += 1
        if self.on_spawn is not None:
            self.on_spawn()
        if self.error is not None:
            raise self.error
        return "fc-gpu", self._cancel

    def _cancel(self) -> None:
        self.cancelled += 1


class _Clock:
    """A wall clock that advances only when slept on."""

    def __init__(self) -> None:
        self.t = 1000.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def _hand_off(store: FakeDict, spawn: _Spawn, clock: _Clock | None = None) -> dict[str, Any]:
    clock = clock or _Clock()
    return handoff.hand_off(store, K, spawn, sleep=clock.sleep, now=clock.now)


def _kind(result: dict[str, Any]) -> str | None:
    return result.get(OUTCOME, {}).get("kind")


def test_a_hand_off_starts_the_gpu_call_once_and_dates_it():
    store, spawn = FakeDict(), _Spawn()
    result = _hand_off(store, spawn)
    assert result == {HANDOFF: {"gpu_call_id": "fc-gpu", "at": 1000.0}}
    assert store[f"{K}:gpu"] == {"gpu_call_id": "fc-gpu", "at": 1000.0}
    assert spawn.spawned == 1


def test_a_rerun_after_the_hand_off_adopts_it_without_spawning_again():
    store = FakeDict()
    first = _hand_off(store, _Spawn())
    again = _Spawn()
    assert handoff.adopt(store, K) == first
    assert _hand_off(store, again) == first
    assert again.spawned == 0


def test_a_cancel_before_the_claim_spawns_nothing():
    store, spawn = FakeDict(), _Spawn()
    handoff.cancel(store, K, cancel_cpu=lambda: None, cancel_gpu=lambda _id: None)
    assert handoff.claimed(store, K) == "cancelled"
    assert _kind(_hand_off(store, spawn)) == "cancelled"
    assert spawn.spawned == 0


def test_a_cancel_during_the_spawn_cancels_the_gpu_call():
    store = FakeDict()
    spawn = _Spawn(on_spawn=lambda: handoff.cancel(store, K, cancel_cpu=lambda: None, cancel_gpu=lambda _id: None))
    assert _kind(_hand_off(store, spawn)) == "cancelled"
    assert spawn.cancelled == 1


def test_a_cancel_after_the_hand_off_cancels_the_gpu_call_and_leaves_the_cpu_stage_alone():
    """Past its claim the CPU stage is only spawning; killing it could strand an unrecorded GPU call."""
    store, cancelled = FakeDict(), []
    _hand_off(store, _Spawn())
    handoff.cancel(store, K, cancel_cpu=lambda: cancelled.append("cpu"), cancel_gpu=cancelled.append)
    assert cancelled == ["fc-gpu"]
    assert not handoff.record_gpu_start(store, K, "fc-gpu")


def test_a_cancel_reaches_the_gpu_call_even_when_the_cpu_call_cannot_be_cancelled():
    store, cancelled = FakeDict(), []
    store[f"{K}:gpu"] = {"gpu_call_id": "fc-gpu", "at": 1.0}

    def already_finished() -> None:
        raise RuntimeError("the CPU call already finished")

    handoff.cancel(store, K, cancel_cpu=already_finished, cancel_gpu=cancelled.append)
    assert cancelled == ["fc-gpu"]


def test_a_gpu_call_starting_while_a_cancel_lands_does_not_run():
    """The GPU call writes its record before reading the flag, so it and the host cannot miss each other."""
    store, cancelled = FakeDict(), []
    store[K] = "starting"
    put = store.put

    def cancel_between_steps(key: Any, value: Any, *, skip_if_exists: bool = False) -> bool:
        written = put(key, value, skip_if_exists=skip_if_exists)
        if key == f"{K}:gpu":
            handoff.cancel(store, K, cancel_cpu=lambda: None, cancel_gpu=cancelled.append)
        return written

    store.put = cancel_between_steps
    assert not handoff.record_gpu_start(store, K, "fc-gpu")
    assert cancelled == ["fc-gpu"]


def test_a_lost_claim_adopts_a_gpu_call_recorded_within_the_grace():
    store, clock = FakeDict(), _Clock()
    store[K] = "starting"

    def record_later(seconds: float) -> None:
        clock.sleep(seconds)
        store[f"{K}:gpu"] = {"gpu_call_id": "fc-late", "at": clock.now()}

    result = handoff.adopt(store, K, sleep=record_later, now=clock.now)
    assert result[HANDOFF]["gpu_call_id"] == "fc-late"
    assert result[HANDOFF]["at"] is not None


def test_a_lost_claim_with_nothing_recorded_is_reported_lost_after_the_grace():
    store, clock = FakeDict(), _Clock()
    store[K] = "starting"
    assert _kind(handoff.adopt(store, K, sleep=clock.sleep, now=clock.now)) == "spawn_unknown"
    assert clock.t >= 1000.0 + handoff.GPU_START_GRACE_SECONDS


def test_a_spawn_that_raises_is_returned_as_an_outcome_not_raised():
    store, spawn = FakeDict(), _Spawn(error=RuntimeError("grpc deadline"))
    result = _hand_off(store, spawn)
    assert _kind(result) == "spawn_unknown"
    assert "grpc deadline" in result[OUTCOME]["message"]
    assert store[f"{K}:gpu"]["unknown"] is True


def test_a_rerun_after_a_failed_spawn_reports_it_lost_without_spawning_again():
    store = FakeDict()
    _hand_off(store, _Spawn(error=RuntimeError("grpc deadline")))
    again = _Spawn()
    assert _kind(_hand_off(store, again)) == "spawn_unknown"
    assert again.spawned == 0


def test_a_gpu_call_whose_spawn_was_reported_lost_does_not_run():
    store = FakeDict()
    _hand_off(store, _Spawn(error=RuntimeError("grpc deadline")))
    assert not handoff.record_gpu_start(store, K, "fc-gpu")


def test_the_gpu_call_may_record_itself_before_the_cpu_stage_does():
    store = FakeDict()
    spawn = _Spawn(on_spawn=lambda: handoff.record_gpu_start(store, K, "fc-gpu", now=lambda: 999.0))
    assert _hand_off(store, spawn) == {HANDOFF: {"gpu_call_id": "fc-gpu", "at": 999.0}}
    assert handoff.record_gpu_start(store, K, "fc-gpu")


def test_an_entry_without_a_call_id_never_breaks_the_hand_off():
    store = FakeDict()
    store[f"{K}:gpu"] = {"unknown": True}
    assert _hand_off(store, _Spawn())[HANDOFF]["gpu_call_id"] == "fc-gpu"


def test_a_second_gpu_call_for_the_same_run_does_not_run():
    store = FakeDict()
    _hand_off(store, _Spawn())
    assert not handoff.record_gpu_start(store, K, "fc-other")


def test_a_failing_store_never_stops_a_first_attempt():
    store, spawn = FakeDict(failing=True), _Spawn()
    assert handoff.claimed(store, K) is None
    assert handoff.begin_attempt(store, K) == 1
    assert _hand_off(store, spawn)[HANDOFF]["gpu_call_id"] == "fc-gpu"
    assert handoff.record_gpu_start(store, K, "fc-gpu")
