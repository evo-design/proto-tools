"""Selection of the backend a call runs on: a Modal deployment or this machine."""

from __future__ import annotations

from typing import Literal

from proto_tools.utils.device import is_remote_device

Device = Literal["modal", "local"]

# The registry's own guard, which derives its set from ``RemoteDevice`` so the type and the
# runtime check cannot drift. ``local`` is the one Device it rejects, which is the question here.
is_remote = is_remote_device


class DeviceUnavailableError(RuntimeError):
    """Raised when the requested backend cannot be used as configured."""


def resolve_device(requested: str | None = None) -> Device:
    """Return the backend calls will use.

    Args:
        requested (str | None): An explicit choice, from ``--device``. ``None`` takes the
            default.

    Returns:
        Device: ``"modal"`` or ``"local"``.

    Raises:
        DeviceUnavailableError: If the name is not a known device.
    """
    choice = requested
    if not choice:
        return "modal"

    if choice == "modal":
        return "modal"

    if choice == "local":
        return "local"

    raise DeviceUnavailableError(f"unknown device {choice!r}; expected 'modal' or 'local'")


def is_deployable(device: Device) -> bool:
    """Report whether the caller can deploy tools to ``device`` themselves."""
    return device == "modal"
