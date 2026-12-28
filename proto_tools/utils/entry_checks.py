"""Context scope for workers executing calls whose pre-dispatch checks have already run.

Pre-dispatch refusals—declared upstream outages and backend-incompatible inputs—belong to the entry
point that receives the call, since it holds the caller's overrides and can surface the refusal
directly. Repeating those checks inside a worker would turn a decided refusal into an opaque worker
exception that the dispatcher retries. Workers run inside :func:`entry_checks_skipped` to skip
these entry-point checks.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_skipped: ContextVar[bool] = ContextVar("entry_checks_skipped", default=False)


@contextmanager
def entry_checks_skipped() -> Iterator[None]:
    """Skip entry-point pre-dispatch checks within this context when running an already-checked call in a worker."""
    token = _skipped.set(True)
    try:
        yield
    finally:
        _skipped.reset(token)


def entry_checks_are_skipped() -> bool:
    """Return whether entry-point pre-dispatch checks are skipped in the current context."""
    return _skipped.get()
