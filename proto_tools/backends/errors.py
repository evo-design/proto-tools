"""Typed refusals of a call that a backend cannot run.

Each one is a ``ValueError``, so callers and pydantic validators that expect one keep working.
A refusal raised while a config is built arrives wrapped in a pydantic ``ValidationError``, and
one raised while a call resolves its backend arrives as is. :func:`find_backend_error` finds it
either way, which lets a test suite run over each backend and skip what that backend does not
implement.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError


class BackendUnavailableError(ValueError):
    """A call cannot run on a backend.

    Attributes:
        tool (str | None): The tool's registry key, or None for a config not yet registered.
        backend (str): The backend that refused.
        reason (str): Why, in a sentence that names the backend.
    """

    def __init__(self, tool: str | None, backend: str, reason: str) -> None:
        """Initialize BackendUnavailableError."""
        self.tool = tool
        self.backend = backend
        self.reason = reason
        super().__init__(f"{tool or 'This config'}: {reason}")

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle with the attributes, so a refusal survives a trip back from a worker process."""
        return _restore, (type(self), self.args, self.__dict__)


def _restore(
    cls: type[BackendUnavailableError], args: tuple[Any, ...], state: dict[str, Any]
) -> BackendUnavailableError:
    """Rebuild a pickled refusal without calling its ``__init__``."""
    error = cls.__new__(cls)
    Exception.__init__(error, *args)
    error.__dict__.update(state)
    return error


class IncompatibleConfigSettingError(BackendUnavailableError):
    """A config sets a value, or a combination of values, the backend does not implement.

    Attributes:
        settings (dict[str, Any]): The refused field values, one for a field marker and several for
            a combination. Empty when an ``incompatible_backend_reason`` override refused.
    """

    def __init__(self, tool: str | None, backend: str, reason: str, settings: dict[str, Any] | None = None) -> None:
        """Initialize IncompatibleConfigSettingError."""
        self.settings = settings or {}
        super().__init__(tool, backend, reason)


class IncompatibleInputError(BackendUnavailableError):
    """A call's inputs carry something the backend does not implement on this device.

    A rule the config's settings cannot express, because what it refuses is in the inputs: a residue
    a build tokenises wrongly, a complex over a checkpoint's token cap. Raised before any of the
    batch is dispatched, by whichever entry point took the call.
    """


class IncompatibleDeviceError(BackendUnavailableError):
    """The backend does not run on the requested kind of device.

    Attributes:
        device (str): The requested device.
    """

    def __init__(self, tool: str | None, backend: str, reason: str, device: str) -> None:
        """Initialize IncompatibleDeviceError."""
        self.device = device
        super().__init__(tool, backend, reason)


class NoVisibleDeviceError(BackendUnavailableError):
    """The backend runs on the requested kind of device, but this machine shows too few of them.

    Attributes:
        device (str): The requested device.
        kinds (tuple[str, ...]): The accelerator kinds that were checked.
    """

    def __init__(self, tool: str | None, backend: str, reason: str, device: str, kinds: tuple[str, ...]) -> None:
        """Initialize NoVisibleDeviceError."""
        self.device = device
        self.kinds = kinds
        super().__init__(tool, backend, reason)


class BackendHardwareError(BackendUnavailableError):
    """This machine cannot run the backend on the requested device."""


class GpuOnlyError(BackendUnavailableError):
    """A ``gpu_only`` tool was asked to run on cpu."""


class NoCompatibleBackendError(BackendUnavailableError):
    """No backend a call could resolve to can run it.

    Attributes:
        errors (dict[str, BackendUnavailableError]): Each candidate backend's refusal, in the order
            they were tried. ``backend`` is the first of them.
    """

    def __init__(self, tool: str | None, errors: dict[str, BackendUnavailableError]) -> None:
        """Initialize NoCompatibleBackendError."""
        self.errors = errors
        reasons = "\n".join(f"  - {error.reason}" for error in errors.values())
        super().__init__(tool, next(iter(errors)), f"no backend can run this call:\n{reasons}")


def find_backend_error(exc: BaseException) -> BackendUnavailableError | None:
    """Return the backend refusal behind ``exc``, or None if it is not one.

    Looks at ``exc`` itself, inside a pydantic ``ValidationError``, and along the exceptions it was
    raised from or during.

    Args:
        exc (BaseException): The exception to inspect.

    Returns:
        BackendUnavailableError | None: The refusal, or None.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, BackendUnavailableError):
            return current
        if isinstance(current, ValidationError):
            for error in current.errors():
                if isinstance(wrapped := error.get("ctx", {}).get("error"), BackendUnavailableError):
                    return wrapped
        current = current.__cause__ or current.__context__
    return None
