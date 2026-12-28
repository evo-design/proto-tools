"""tests/_gpu_refusals.py.

Skip a ``uses_gpu`` test that was refused only because its GPU kinds are not visible here, and a
``uses_env`` test whose environment is not verified on this platform, or whose backend refused this
machine's hardware. A ``benchmark`` skips on an unverified platform too.

A test without a ``kind`` runs on any machine with a GPU, so a tool whose backends run only on cuda
refuses it on a Mac. That refusal skips the test. A refusal on a kind that is visible fails it, so a
table that loses ``cuda`` fails on a CUDA host. A test pinned with ``uses_gpu(kind=...)`` never skips
this way. A backend's own hardware check (a driver too old, say) skips any ``uses_env`` or
``uses_gpu`` test, pinned or not; a refusal of the config's settings never skips. ``conftest.py``
registers this module as a plugin, whose hooks check what a test's setup and call raise.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest

from proto_tools.backends import (
    BackendHardwareError,
    BackendUnavailableError,
    IncompatibleDeviceError,
    NoCompatibleBackendError,
    NoVisibleDeviceError,
    find_backend_error,
)
from proto_tools.utils.device import visible_gpus
from proto_tools.utils.platforms import UnverifiedPlatformWarning

PLUGIN_NAME = "gpu_refusals"


def _none_visible(kinds: tuple[str, ...]) -> bool:
    """Return whether no GPU of any of ``kinds`` is visible here."""
    return not any(visible_gpus(kind) for kind in kinds)


def machine_refusal(exc: BaseException, *, invisible_kinds: bool) -> str | None:
    """Return the refusal behind ``exc`` if every backend refused for reasons of this machine alone, else None.

    A backend's refusal is of this machine when its hardware check failed, or, with
    ``invisible_kinds``, when none of the kinds it runs on is visible here. A ``gpu`` request checks
    every accelerator kind of a backend's table, so the kinds a :class:`NoVisibleDeviceError` names
    are that table's. Each backend is judged on its own, so one refusing the hardware and another
    an invisible kind still skips. A cpu fallback refused only for lack of a cpu entry is judged by
    the GPU refusal it was raised from.

    Args:
        exc (BaseException): The exception a test raised.
        invisible_kinds (bool): Whether a refusal for kinds not visible here counts, as it does for a
            ``uses_gpu`` test without a ``kind``.

    Returns:
        str | None: The refusal's message, or None when the test should fail.
    """
    refusal = find_backend_error(exc)
    if refusal is None:
        return None
    refusal = _gpu_refusal(refusal)

    def of_this_machine(r: BackendUnavailableError) -> bool:
        return isinstance(r, BackendHardwareError) or (
            invisible_kinds and isinstance(r, NoVisibleDeviceError) and _none_visible(r.kinds)
        )

    return str(refusal) if all(of_this_machine(r) for r in _refusals(refusal)) else None


def _gpu_refusal(refusal: BackendUnavailableError) -> BackendUnavailableError:
    """Return the GPU refusal a cpu fallback was raised from, or ``refusal`` itself.

    A call that leaves ``device`` unset retries on cpu when the GPU refuses it. A backend with no cpu
    entry refuses that retry too, and the retry's refusal is raised from the GPU's, which is the one
    that says why.
    """
    cause = refusal.__cause__
    if isinstance(cause, BackendUnavailableError) and all(
        isinstance(r, IncompatibleDeviceError) and r.device == "cpu" for r in _refusals(refusal)
    ):
        return cause
    return refusal


def _refusals(refusal: BackendUnavailableError) -> list[BackendUnavailableError]:
    """Return each backend's refusal inside ``refusal``, or ``refusal`` itself."""
    return list(refusal.errors.values()) if isinstance(refusal, NoCompatibleBackendError) else [refusal]


def skips_unverified_platforms(item: pytest.Item) -> bool:
    """Return whether ``item`` can build a tool env, and so skips where that env is not verified.

    A benchmark dispatched to Modal builds nothing here, so it is never refused for this platform.
    """
    return any(item.get_closest_marker(name) is not None for name in ("uses_env", "benchmark"))


def _skip_refused(item: pytest.Item, exc: Exception) -> None:
    """Skip ``item`` if it was refused for reasons of this machine alone.

    A ``uses_env`` test (every ``uses_gpu`` test is one) or a benchmark skips on an
    :class:`UnverifiedPlatformWarning`, which ``PROTO_STRICT_PLATFORMS`` raises. Failing that, a
    ``uses_env`` or ``uses_gpu`` test skips when every backend refused this machine's hardware, or,
    for a ``uses_gpu`` test without a kind, kinds not visible here (:func:`machine_refusal`).
    """
    if isinstance(exc, UnverifiedPlatformWarning) and skips_unverified_platforms(item):
        pytest.skip(str(exc))
    uses_env = item.get_closest_marker("uses_env") is not None
    markers = list(item.iter_markers("uses_gpu"))
    if not (uses_env or markers):
        return
    invisible_kinds = bool(markers) and not any(marker.kwargs.get("kind") for marker in markers)
    if (refusal := machine_refusal(exc, invisible_kinds=invisible_kinds)) is not None:
        pytest.skip(f"refused on this machine: {refusal}")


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
