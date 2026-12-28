"""tests/_mock_backend.py.

Registers ``mockbe``, a throwaway backend whose hardware check reads ``MOCKBE_STATE["reason"]``, so
test configs can name it in ``supported_backend_devices`` when their class is defined.
"""

from __future__ import annotations

from typing import Any

from proto_tools.backends import BackendSpec, register_backend

MOCKBE = "mockbe"

# What mockbe's hardware check returns; a test sets it through monkeypatch.setitem
MOCKBE_STATE: dict[str, Any] = {"reason": None}


def _mockbe_hardware_reason(_device: str) -> str | None:
    """Return the hardware refusal the running test asked for."""
    return MOCKBE_STATE["reason"]


MOCKBE_SPEC = BackendSpec(
    name=MOCKBE, label="Mock", description="Test backend.", hardware_reason=_mockbe_hardware_reason
)

register_backend(MOCKBE_SPEC)
