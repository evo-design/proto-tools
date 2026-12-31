"""Typed exceptions raised when a backend cannot run a call.

All exceptions inherit from ``ValueError`` so callers and Pydantic validators expecting one
continue to work. Errors raised during config construction arrive wrapped in a Pydantic
``ValidationError``, while errors raised during backend resolution arrive directly.
:func:`find_backend_error` unwraps either form, allowing callers and tests to inspect or skip
unsupported backend cases uniformly.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError


class BackendUnavailableError(ValueError):
    """Raised when a call cannot run on a backend.

    Attributes:
        tool (str | None): Registry key of the tool, or ``None`` if the config is not registered.
        backend (str): Name of the backend that refused the call.
        reason (str): Explanation of why the call was refused, naming the backend.
    """

    def __init__(self, tool: str | None, backend: str, reason: str) -> None:
        """Initialize BackendUnavailableError."""
        self.tool = tool
        self.backend = backend
        self.reason = reason
        super().__init__(f"{tool or 'This config'}: {reason}")

    def __reduce__(self) -> tuple[Any, ...]:
        """Preserve custom attributes across pickling when returning errors from worker processes."""
        return _restore, (type(self), self.args, self.__dict__)


def _restore(
    cls: type[BackendUnavailableError], args: tuple[Any, ...], state: dict[str, Any]
) -> BackendUnavailableError:
    """Reconstruct a pickled ``BackendUnavailableError`` without calling ``__init__``."""
    error = cls.__new__(cls)
    Exception.__init__(error, *args)
    error.__dict__.update(state)
    return error


class IncompatibleConfigSettingError(BackendUnavailableError):
    """Raised when a config uses a setting or combination of settings unsupported by a backend.

    Attributes:
        settings (dict[str, Any]): Incompatible field values (one entry for a field marker, multiple
            for a combination). Empty when raised from a custom ``incompatible_backend_reason``
            override.
    """

    def __init__(self, tool: str | None, backend: str, reason: str, settings: dict[str, Any] | None = None) -> None:
        """Initialize IncompatibleConfigSettingError."""
        self.settings = settings or {}
        super().__init__(tool, backend, reason)


class IncompatibleInputError(BackendUnavailableError):
    """Raised when a call's inputs are unsupported by the backend on the target device.

    Covers input-dependent constraints that cannot be expressed in config fields alone (for example,
    an unsupported residue or a complex exceeding a checkpoint's token cap). Raised by the entry
    point before any part of the batch is dispatched.
    """


class IncompatibleDeviceError(BackendUnavailableError):
    """Raised when the backend does not support the requested device kind.

    Attributes:
        device (str): Requested device string.
    """

    def __init__(self, tool: str | None, backend: str, reason: str, device: str) -> None:
        """Initialize IncompatibleDeviceError."""
        self.device = device
        super().__init__(tool, backend, reason)


class NoVisibleDeviceError(BackendUnavailableError):
    """Raised when the backend supports the requested device kind, but too few matching devices are visible.

    Attributes:
        device (str): Requested device string.
        kinds (tuple[str, ...]): Accelerator kinds that were probed.
    """

    def __init__(self, tool: str | None, backend: str, reason: str, device: str, kinds: tuple[str, ...]) -> None:
        """Initialize NoVisibleDeviceError."""
        self.device = device
        self.kinds = kinds
        super().__init__(tool, backend, reason)


class BackendHardwareError(BackendUnavailableError):
    """Raised when this machine's hardware cannot run the backend on the requested device."""


class GpuOnlyError(BackendUnavailableError):
    """Raised when a ``gpu_only`` tool is asked to run on CPU."""


class NoCompatibleBackendError(BackendUnavailableError):
    """Raised when no candidate backend can run the call.

    Attributes:
        errors (dict[str, BackendUnavailableError]): Mapping from each candidate backend to its
            refusal error, in the order tried. ``backend`` is set to the first candidate.
    """

    def __init__(self, tool: str | None, errors: dict[str, BackendUnavailableError]) -> None:
        """Initialize NoCompatibleBackendError."""
        self.errors = errors
        reasons = "\n".join(f"  - {error.reason}" for error in errors.values())
        super().__init__(tool, next(iter(errors)), f"no backend can run this call:\n{reasons}")


def find_backend_error(exc: BaseException) -> BackendUnavailableError | None:
    """Extract the underlying ``BackendUnavailableError`` from ``exc``, if present.

    Checks ``exc`` directly, inspects errors wrapped inside a Pydantic ``ValidationError``, and
    walks the ``__cause__`` / ``__context__`` chain.

    Args:
        exc (BaseException): Exception to inspect.

    Returns:
        BackendUnavailableError | None: The underlying backend error, or ``None`` if not found.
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
