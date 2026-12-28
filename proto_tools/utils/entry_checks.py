"""The scope a worker runs a call in, where the entry point's pre-dispatch refusals are not repeated.

Some refusals belong to whoever took the call: declared outages, and inputs a backend cannot run.
Both are decided before any work is dispatched, by the entry point that holds the caller's
overrides and can answer with the refusal itself. A worker has neither. Repeating the check there
turns a decided refusal into an opaque exception that the dispatcher retries, so a worker enters
:func:`entry_checks_skipped` and leaves those questions to the entry point that already asked them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_skipped: ContextVar[bool] = ContextVar("entry_checks_skipped", default=False)


@contextmanager
def entry_checks_skipped() -> Iterator[None]:
    """Skip the entry point's pre-dispatch refusals within this context, for a worker running a checked call."""
    token = _skipped.set(True)
    try:
        yield
    finally:
        _skipped.reset(token)


def entry_checks_are_skipped() -> bool:
    """Whether this context runs a call whose pre-dispatch refusals the entry point already decided."""
    return _skipped.get()
