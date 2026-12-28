"""The ``mock_metal`` backend, a stand-in for a native Metal engine such as ``colabfold_metal``.

Mock tools import this module before defining their configs so the backend is registered before any
device table references it. Re-registering on re-import is a no-op.
"""

from __future__ import annotations

from proto_tools.backends import BackendSpec, platform_key, register_backend

MOCK_METAL = "mock_metal"

_APPLE_SILICON = "darwin-arm64"


def _apple_silicon_only(_device: str) -> str | None:
    """Return None on Apple Silicon Macs, or a rejection reason on other platforms."""
    here = platform_key()
    return None if here == _APPLE_SILICON else f"it needs an Apple silicon Mac, and this is {here}"


register_backend(
    BackendSpec(
        name=MOCK_METAL,
        label="Mock Metal",
        description="A test stand-in for a native Metal backend.",
        hardware_reason=_apple_silicon_only,
        preferred_on=frozenset({_APPLE_SILICON}),
        aliases=frozenset({"mock-metal"}),
    )
)
