"""tests/_gpu_refusals.py.

Skip a ``uses_gpu`` test that was refused only because its GPU kinds are not visible here, and a
``uses_env`` test whose environment is not verified on this platform.

A test without a ``kind`` runs on any machine with a GPU, so a tool whose backends run only on cuda
refuses it on a Mac. That refusal skips the test. A refusal on a kind that is visible fails it, so a
table that loses ``cuda`` fails on a CUDA host. A test pinned with ``uses_gpu(kind=...)`` never skips
this way. ``conftest.py`` registers this module as a plugin, whose hooks check what a test's setup and
call raise.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest

from proto_tools.backends import NoCompatibleBackendError, NoVisibleDeviceError, find_backend_error
from proto_tools.utils.device import visible_gpus
from proto_tools.utils.platforms import UnverifiedPlatformWarning

PLUGIN_NAME = "gpu_refusals"


def _none_visible(kinds: tuple[str, ...]) -> bool:
    """Return whether no GPU of any of ``kinds`` is visible here."""
    return not any(visible_gpus(kind) for kind in kinds)


def invisible_kind_refusal(exc: BaseException) -> str | None:
    """Return the refusal behind ``exc`` if every backend refused only for kinds not visible here, else None.

    A ``gpu`` request checks every accelerator kind of a backend's table, so the kinds a
    :class:`NoVisibleDeviceError` names are that table's.

    Args:
        exc (BaseException): The exception a test raised.

    Returns:
        str | None: The refusal's message, or None when the test should fail.
    """
    refusal = find_backend_error(exc)
    if refusal is None:
        return None
    refusals = list(refusal.errors.values()) if isinstance(refusal, NoCompatibleBackendError) else [refusal]
    if all(isinstance(r, NoVisibleDeviceError) and _none_visible(r.kinds) for r in refusals):
        return str(refusal)
    return None


def _skip_refused(item: pytest.Item, exc: Exception) -> None:
    """Skip ``item`` if it was refused for reasons of this machine alone.

    A ``uses_env`` test (every ``uses_gpu`` test is one) skips on an :class:`UnverifiedPlatformWarning`,
    which ``PROTO_STRICT_PLATFORMS`` raises. A ``uses_gpu`` test without a kind skips when ``exc``
    refused it only for kinds not visible here.
    """
    if isinstance(exc, UnverifiedPlatformWarning) and item.get_closest_marker("uses_env") is not None:
        pytest.skip(str(exc))
    markers = list(item.iter_markers("uses_gpu"))
    pinned = any(marker.kwargs.get("kind") for marker in markers)
    if markers and not pinned and (refusal := invisible_kind_refusal(exc)) is not None:
        pytest.skip(f"refused on GPU kinds not visible here: {refusal}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    """Skip a test whose fixtures were refused for reasons of this machine alone."""
    try:
        return (yield)
    except Exception as exc:
        _skip_refused(item, exc)
        raise


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    """Skip a test that was refused for reasons of this machine alone."""
    try:
        return (yield)
    except Exception as exc:
        _skip_refused(item, exc)
        raise
