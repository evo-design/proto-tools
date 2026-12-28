"""Execution backends: the engines a tool can run on besides its reference implementation.

Every tool runs on the ``reference`` backend, its upstream implementation. A config lists the
backends its toolkit implements, with the device kinds each runs on, in ``supported_backend_devices``
and picks one with its ``backend`` field, which ``None`` resolves per call (see
:meth:`proto_tools.utils.base_config.BaseConfig.resolve_execution`). This module registers the
backends that exist. Each one is described by a :class:`BackendSpec` that names it and says
whether this machine can run it.

See ``notes/backends.md``.
"""

from __future__ import annotations

import platform
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from proto_tools.backends.errors import (
    BackendHardwareError,
    BackendUnavailableError,
    GpuOnlyError,
    IncompatibleConfigSettingError,
    IncompatibleDeviceError,
    NoCompatibleBackendError,
    NoVisibleDeviceError,
    find_backend_error,
)

__all__ = [
    "BACKEND_ENV_VAR",
    "BackendDevices",
    "REFERENCE",
    "BackendHardwareError",
    "BackendSpec",
    "BackendUnavailableError",
    "GpuOnlyError",
    "IncompatibleCombination",
    "IncompatibleConfigSettingError",
    "IncompatibleDeviceError",
    "NoCompatibleBackendError",
    "NoVisibleDeviceError",
    "backend_names",
    "find_backend_error",
    "get_backend",
    "platform_key",
    "register_backend",
]

REFERENCE = "reference"

# Names a backend to prefer when a config leaves ``backend`` unset.
BACKEND_ENV_VAR = "PROTO_BACKEND"

# A config's ``supported_backend_devices``: each backend it implements, with the device kinds it runs on
BackendDevices: TypeAlias = Mapping[str, AbstractSet[str]]


def _runs_anywhere(_device: str) -> str | None:
    """Hardware check of a backend with no requirement beyond its device kinds."""
    return None


@dataclass(frozen=True)
class IncompatibleCombination:
    """Field values a backend does not implement together.

    It matches a config when every listed field holds one of its listed values. A config lists these
    in ``backend_incompatible_combinations``. A value refused on its own takes
    ``ConfigField(backend_incompatible_values=...)`` instead.

    Attributes:
        backend (str): A backend name, or ``"<backend>:<device kind>"`` for one build only.
        values (dict[str, tuple[Any, ...]]): Each field's refused values, for two or more fields.
    """

    backend: str
    values: dict[str, tuple[Any, ...]]

    def __post_init__(self) -> None:
        """Reject a single field and a value set that is not a tuple."""
        if len(self.values) < 2:
            raise TypeError(
                f"IncompatibleCombination({self.backend!r}): list two or more fields; "
                "a single field takes ConfigField(backend_incompatible_values=...)"
            )
        for name, options in self.values.items():
            if not isinstance(options, tuple):
                raise TypeError(
                    f"IncompatibleCombination({self.backend!r}): values[{name!r}] must be a tuple, got {options!r}"
                    " (a one-value tuple needs a trailing comma)"
                )


@dataclass(frozen=True)
class BackendSpec:
    """One execution backend.

    Attributes:
        name (str): Identifier used in ``config.backend`` and ``PROTO_BACKEND``.
        label (str): Human-readable name.
        description (str): One line on what the backend is.
        hardware_reason (Callable[[str], str | None]): Returns why this machine cannot run the
            backend on a local device string such as ``"cuda:0"``, or None when it can.
        preferred_on (frozenset[str]): Platform keys (see :func:`platform_key`) where an
            unspecified backend resolves to this one ahead of ``reference``.
    """

    name: str
    label: str
    description: str
    hardware_reason: Callable[[str], str | None] = _runs_anywhere
    preferred_on: frozenset[str] = field(default_factory=frozenset)


_BACKENDS: dict[str, BackendSpec] = {}


def register_backend(spec: BackendSpec) -> None:
    """Register a backend.

    Args:
        spec (BackendSpec): The backend to register.

    Registering an identical spec again does nothing, so a module that registers a backend can be
    imported again. Callables compare by where they are defined.

    Raises:
        ValueError: If a different backend of that name is already registered, or the name is not a
            lowercase identifier usable in a directory or environment variable name.
    """
    if (registered := _BACKENDS.get(spec.name)) is not None:
        if _identity(registered) == _identity(spec):
            return
        raise ValueError(f"Backend {spec.name!r} is already registered")
    if not spec.name.isidentifier() or spec.name != spec.name.lower() or spec.name == "helpers":
        raise ValueError(
            f"Backend name {spec.name!r} must be a lowercase identifier other than 'helpers' "
            "(standalone_helpers/ is the published helper package)"
        )
    _BACKENDS[spec.name] = spec


def _identity(spec: BackendSpec) -> tuple[Any, ...]:
    """Return ``spec``'s fields with each callable named by its module and qualified name."""
    return tuple((value.__module__, value.__qualname__) if callable(value) else value for value in vars(spec).values())


def get_backend(name: str) -> BackendSpec:
    """Return the registered backend called ``name``.

    Args:
        name (str): Backend name.

    Returns:
        BackendSpec: The backend.

    Raises:
        ValueError: If no backend of that name is registered.
    """
    try:
        return _BACKENDS[name]
    except KeyError:
        raise ValueError(f"Unknown backend {name!r}; registered: {sorted(_BACKENDS)}") from None


def backend_names() -> list[str]:
    """Return every registered backend name, ``reference`` first.

    Returns:
        list[str]: Backend names.
    """
    return [REFERENCE, *sorted(name for name in _BACKENDS if name != REFERENCE)]


def platform_key() -> str:
    """Return this machine's platform as ``<os>-<arch>``, e.g. ``linux-x86_64`` or ``darwin-arm64``.

    Returns:
        str: The platform key.
    """
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "arm64" if platform.system() == "Darwin" else "aarch64"}.get(
        machine, machine
    )
    return f"{platform.system().lower()}-{machine}"


register_backend(
    BackendSpec(
        name=REFERENCE,
        label="Reference",
        description="The model's upstream implementation, in its own environment.",
    )
)
