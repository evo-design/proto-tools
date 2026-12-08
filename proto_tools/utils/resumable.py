"""Let long remote work pick up where an interrupted attempt left off.

A host that may rerun the same call, such as a container rescheduled after a crash or preemption,
binds a :class:`ResumeStore` with :func:`resume_scope`. Code that submits remote work records its
handle with :func:`remember` and looks it up with :func:`recall` before submitting again, so a
rerun keeps polling the work already queued instead of starting over.

Resuming is best effort. Without a bound store both helpers do nothing, and a store that fails is
logged and ignored, so an error here never fails the work itself.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

logger = logging.getLogger(__name__)


class ResumeStore(Protocol):
    """Durable string storage that outlives one attempt of a call."""

    def get(self, key: str) -> str | None:
        """Return the value stored under ``key``, or ``None``."""
        ...

    def set(self, key: str, value: str) -> None:
        """Store ``value`` under ``key``, replacing any earlier value."""
        ...


_STORE: ContextVar[ResumeStore | None] = ContextVar("proto_tools_resume_store", default=None)


@contextmanager
def resume_scope(store: ResumeStore | None) -> Iterator[None]:
    """Bind ``store`` for the code inside the block. ``None`` binds nothing.

    Args:
        store (ResumeStore | None): Where remote work records its handles.
    """
    if store is None:
        yield
        return
    token = _STORE.set(store)
    try:
        yield
    finally:
        _STORE.reset(token)


def current_store() -> ResumeStore | None:
    """Return the store bound in this context, or ``None``."""
    return _STORE.get()


def recall(key: str) -> str | None:
    """Return the handle an earlier attempt recorded under ``key``, or ``None``."""
    store = _STORE.get()
    if store is None:
        return None
    try:
        return store.get(key)
    except Exception:
        logger.warning("Could not read resume state for %s; starting fresh", key, exc_info=True)
        return None


def remember(key: str, value: str) -> None:
    """Record ``value`` under ``key`` so a later attempt can resume it."""
    store = _STORE.get()
    if store is None:
        return
    try:
        store.set(key, value)
    except Exception:
        logger.warning("Could not record resume state for %s", key, exc_info=True)


__all__ = ["ResumeStore", "current_store", "recall", "remember", "resume_scope"]
