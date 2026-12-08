"""Share a tool call's wall-clock deadline with the code it runs.

The registry opens a :func:`deadline` from ``config.effective_timeout()`` around every tool
call. The shared HTTP session
(:mod:`proto_tools.utils.http_session`), :func:`~proto_tools.utils.polling.poll_until_complete`
and :func:`sleep_within_deadline` read the deadline from a ``ContextVar`` without needing a separate timeout argument. They raise
:class:`DeadlineExceededError` once it passes. This is what bounds tools that run in the caller's
process, where no subprocess can be killed when the timeout elapses.

A host can also bind a stop signal with :func:`stop_scope`, for a run it must end early, such as
one cancelled while running in the host's own process. The same waits then raise
:class:`RunStopped` as soon as the signal is set.

A ``ContextVar`` is not copied into ``ThreadPoolExecutor`` workers. Wrap work submitted to an
executor with :func:`propagate`.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import ParamSpec, TypeVar

from proto_tools.utils.resumable import current_store, resume_scope

P = ParamSpec("P")
T = TypeVar("T")

_DEADLINE: ContextVar[float | None] = ContextVar("proto_tools_deadline", default=None)
_STOP: ContextVar[threading.Event | None] = ContextVar("proto_tools_stop", default=None)


class DeadlineExceededError(TimeoutError):
    """The tool call's ``config.timeout`` elapsed."""


class RunStopped(BaseException):
    """The host stopped the run, for example because it was cancelled.

    A ``BaseException``, like ``KeyboardInterrupt``, so the ``except Exception`` blocks that keep
    one failed submission from ending a batch, and the registry's error capture, let it through.
    """


@contextmanager
def deadline(seconds: float | None) -> Iterator[None]:
    """Set a deadline ``seconds`` from now for the code inside the block.

    A nested deadline never extends an enclosing one: the earlier of the two applies.

    Args:
        seconds (float | None): Budget in seconds. ``None`` leaves any enclosing deadline as is.
    """
    if seconds is None:
        yield
        return
    with _at(time.monotonic() + seconds):
        yield


@contextmanager
def _at(when: float | None) -> Iterator[None]:
    """Apply the absolute monotonic deadline ``when``, keeping an earlier enclosing one."""
    current = _DEADLINE.get()
    if when is None or (current is not None and current <= when):
        yield
        return
    # Restore the previous deadline when this context exits.
    token = _DEADLINE.set(when)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


@contextmanager
def stop_scope(event: threading.Event | None) -> Iterator[None]:
    """Stop waits inside the block as soon as ``event`` is set. ``None`` binds nothing.

    Args:
        event (threading.Event | None): Set by the host to stop the run.
    """
    if event is None:
        yield
        return
    token = _STOP.set(event)
    try:
        yield
    finally:
        _STOP.reset(token)


def stopped() -> bool:
    """Return True when a stop signal is bound and has been set."""
    event = _STOP.get()
    return event is not None and event.is_set()


def remaining() -> float | None:
    """Return the seconds left before the deadline (negative once passed), or ``None`` without one."""
    when = _DEADLINE.get()
    return None if when is None else when - time.monotonic()


def expired() -> bool:
    """Return True when a deadline is set and has passed."""
    left = remaining()
    return left is not None and left <= 0


def check_deadline(what: str) -> None:
    """Raise when the run was stopped or its deadline has passed.

    Raises:
        RunStopped: When the host has stopped the run.
        DeadlineExceededError: When the deadline has passed.
    """
    if stopped():
        raise RunStopped(f"Stopped {what}")
    if expired():
        raise DeadlineExceededError(f"Timed out {what}: the tool's timeout elapsed")


def sleep_within_deadline(seconds: float, what: str) -> None:
    """Sleep for ``seconds``, stopping at the deadline if the full wait will not fit.

    If the wait would reach or pass the deadline, sleep for the remaining time
    before raising. The work after that wait could not start in time. A bound stop signal ends
    the wait as soon as it is set.

    Raises:
        RunStopped: When the host stops the run before or during the wait.
        DeadlineExceededError: When ``seconds`` does not fit in the time remaining.
    """
    left = remaining()
    timed_out = left is not None and seconds >= left
    wait = max(seconds if left is None else min(seconds, left), 0.0)
    event = _STOP.get()
    if event is None:
        time.sleep(wait)
    elif event.is_set() or event.wait(wait):
        raise RunStopped(f"Stopped {what}")
    if timed_out:
        raise DeadlineExceededError(f"Timed out {what}: the tool's timeout elapsed")


def propagate(fn: Callable[P, T]) -> Callable[P, T]:
    """Return ``fn`` bound to the caller's run scope, for running in another thread.

    The run scope is the deadline, the stop signal and the resume store
    (:mod:`proto_tools.utils.resumable`) active when ``propagate`` was called.

    Args:
        fn (Callable[P, T]): Work to submit to an executor.

    Returns:
        Callable[P, T]: ``fn`` running under the caller's run scope.
    """
    # Capture the caller's scope before the work moves to another thread.
    when, event, store = _DEADLINE.get(), _STOP.get(), current_store()

    @functools.wraps(fn)
    def bound(*args: P.args, **kwargs: P.kwargs) -> T:
        with _at(when), stop_scope(event), resume_scope(store):
            return fn(*args, **kwargs)

    return bound


__all__ = [
    "DeadlineExceededError",
    "RunStopped",
    "check_deadline",
    "deadline",
    "expired",
    "propagate",
    "remaining",
    "sleep_within_deadline",
    "stop_scope",
    "stopped",
]
