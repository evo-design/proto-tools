"""Tests for proto_tools.utils.deadlines."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from proto_tools.utils.deadlines import (
    DeadlineExceededError,
    RunStopped,
    check_deadline,
    deadline,
    propagate,
    remaining,
    sleep_within_deadline,
    stop_scope,
)
from proto_tools.utils.resumable import current_store, resume_scope


def test_nested_deadline_never_extends_the_enclosing_one():
    with deadline(1.0):
        outer = remaining()
        with deadline(100.0):
            assert remaining() <= outer
        with deadline(0.1):
            assert remaining() <= 0.1
        assert remaining() == pytest.approx(outer, abs=0.05)
    assert remaining() is None


def test_none_budget_keeps_the_enclosing_deadline():
    with deadline(1.0), deadline(None):
        assert remaining() is not None


def test_check_deadline_raises_once_passed():
    with deadline(0.01):
        time.sleep(0.02)
        with pytest.raises(DeadlineExceededError, match="fetching x"):
            check_deadline("fetching x")


def test_sleep_that_cannot_fit_ends_at_the_deadline_not_before():
    started = time.monotonic()
    with deadline(0.3), pytest.raises(DeadlineExceededError):
        sleep_within_deadline(10.0, "waiting")
    assert 0.28 <= time.monotonic() - started < 0.5


def test_propagate_carries_the_deadline_into_executor_threads():
    with deadline(5.0), ThreadPoolExecutor(2) as pool:
        bare = pool.submit(remaining).result()
        bound = list(pool.map(propagate(lambda _: remaining()), range(3)))
    assert bare is None
    assert all(left is not None and 0 < left <= 5.0 for left in bound)


def test_a_stop_ends_a_wait_as_soon_as_it_is_set():
    """A cancelled in-process run must not sit out the rest of its poll interval."""
    event = threading.Event()
    threading.Timer(0.05, event.set).start()
    started = time.monotonic()
    with stop_scope(event), pytest.raises(RunStopped, match="polling"):
        sleep_within_deadline(10.0, "polling")
    assert time.monotonic() - started < 1.0


def test_a_stop_set_before_the_wait_raises_without_waiting():
    event = threading.Event()
    event.set()
    with stop_scope(event):
        with pytest.raises(RunStopped):
            check_deadline("submitting")
        started = time.monotonic()
        with pytest.raises(RunStopped):
            sleep_within_deadline(10.0, "polling")
    assert time.monotonic() - started < 0.5


def test_a_stop_is_not_caught_by_handlers_meant_for_failures():
    """Per-item ``except Exception`` blocks keep a batch going; a stop must still end it."""
    event = threading.Event()
    event.set()
    with stop_scope(event), pytest.raises(RunStopped):
        try:
            sleep_within_deadline(1.0, "polling")
        except Exception:
            pytest.fail("a stop was swallowed as an ordinary failure")


def test_an_unset_stop_leaves_the_wait_and_the_deadline_alone():
    with stop_scope(threading.Event()), deadline(0.2), pytest.raises(DeadlineExceededError):
        sleep_within_deadline(10.0, "waiting")
    with stop_scope(threading.Event()):
        sleep_within_deadline(0.01, "waiting")


def test_a_none_scope_keeps_the_enclosing_stop_and_store():
    """``None`` binds nothing, as ``deadline(None)`` does, so nesting one cannot undo a cancel."""
    event, store = threading.Event(), object()
    event.set()
    with stop_scope(event), resume_scope(store), stop_scope(None), resume_scope(None):  # type: ignore[arg-type]
        assert current_store() is store
        with pytest.raises(RunStopped):
            check_deadline("polling")


def test_propagate_carries_the_stop_and_the_resume_store_into_executor_threads():
    event, store = threading.Event(), object()

    def scope(_: int) -> tuple[bool, object]:
        try:
            sleep_within_deadline(0.0, "checking")
        except RunStopped:
            return True, current_store()
        return False, current_store()

    event.set()
    with stop_scope(event), resume_scope(store), ThreadPoolExecutor(2) as pool:  # type: ignore[arg-type]
        bare = pool.submit(scope, 0).result()
        bound = list(pool.map(propagate(scope), range(3)))
    assert bare == (False, None), "a bare thread inherits nothing, which is why propagate exists"
    assert bound == [(True, store)] * 3
