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
import re
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from proto_tools.backends.errors import (
    BackendHardwareError,
    BackendUnavailableError,
    GpuOnlyError,
    IncompatibleConfigSettingError,
    IncompatibleDeviceError,
    IncompatibleInputError,
    NoCompatibleBackendError,
    NoVisibleDeviceError,
    find_backend_error,
)

__all__ = [
    "BACKEND_ENV_VAR",
    "BACKEND_STRICT_ENV_VAR",
    "BackendDevices",
    "REFERENCE",
    "BackendHardwareError",
    "BackendSpec",
    "BackendUnavailableError",
    "GpuOnlyError",
    "IncompatibleCombination",
    "IncompatibleConfigSettingError",
    "IncompatibleDeviceError",
    "IncompatibleInputError",
    "NoCompatibleBackendError",
    "NoVisibleDeviceError",
    "backend_choices",
    "backend_names",
    "canonical_backend",
    "find_backend_error",
    "get_backend",
    "invalid_backend_reason",
    "platform_key",
    "register_backend",
    "standalone_dir_name",
]

REFERENCE = "reference"

# Names a backend to prefer when a config leaves ``backend`` unset.
BACKEND_ENV_VAR = "PROTO_BACKEND"

# "1" makes a refused ``PROTO_BACKEND`` raise instead of resolving another backend.
BACKEND_STRICT_ENV_VAR = "PROTO_BACKEND_STRICT"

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
        aliases (frozenset[str]): Other names accepted for the backend wherever a backend is named,
            e.g. ``colabfold-metal`` for ``colabfold_metal``. Each names this backend everywhere.
    """

    name: str
    label: str
    description: str
    hardware_reason: Callable[[str], str | None] = _runs_anywhere
    preferred_on: frozenset[str] = field(default_factory=frozenset)
    aliases: frozenset[str] = field(default_factory=frozenset)


_BACKENDS: dict[str, BackendSpec] = {}
# Each alias, with the backend it names
_ALIASES: dict[str, str] = {}
# An alias is typed, never used in a path, so it may hold hyphens and dots
_ALIAS_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")


def register_backend(spec: BackendSpec) -> None:
    """Register a backend.

    Args:
        spec (BackendSpec): The backend to register.

    Registering an identical spec again does nothing, so a module that registers a backend can be
    imported again. Callables compare by where they are defined.

    Raises:
        ValueError: If a different backend of that name is already registered, the name is not a
            lowercase identifier usable in a directory or environment variable name, or the name or
            an alias is already a backend's name or alias.
    """
    if (registered := _BACKENDS.get(spec.name)) is not None:
        if _identity(registered) == _identity(spec):
            return
        raise ValueError(f"Backend {spec.name!r} is already registered")
    if not spec.name.isidentifier() or spec.name != spec.name.lower() or spec.name == "helpers" or "__" in spec.name:
        raise ValueError(
            f"Backend name {spec.name!r} must be a lowercase identifier other than 'helpers' "
            "(standalone_helpers/ is the published helper package), without '__' (it separates the "
            "backend from the toolkit in environment names)"
        )
    if spec.name in _ALIASES:
        raise ValueError(f"Backend name {spec.name!r} is already the alias of backend {_ALIASES[spec.name]!r}")
    for alias in spec.aliases:
        if not _ALIAS_RE.fullmatch(alias):
            raise ValueError(f"Alias {alias!r} of backend {spec.name!r} must be lowercase, without spaces")
        if alias == spec.name or alias in _BACKENDS:
            raise ValueError(f"Alias {alias!r} of backend {spec.name!r} is already a backend")
        if alias in _ALIASES:
            raise ValueError(
                f"Alias {alias!r} of backend {spec.name!r} is already the alias of backend {_ALIASES[alias]!r}"
            )
    _BACKENDS[spec.name] = spec
    _ALIASES.update(dict.fromkeys(spec.aliases, spec.name))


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


def canonical_backend(name: str) -> str:
    """Return the backend ``name`` refers to: the backend it is an alias of, or else ``name`` itself.

    Args:
        name (str): A backend name or alias.

    Returns:
        str: The backend's name.
    """
    return _ALIASES.get(name, name)


def backend_choices(backends: Iterable[str]) -> list[str]:
    """Return ``backends``, then their aliases: every name a caller may pass for one of them.

    Args:
        backends (Iterable[str]): Backend names.

    Returns:
        list[str]: The names, then the aliases of each in turn, sorted per backend.
    """
    names = list(backends)
    return names + [alias for name in names for alias in sorted(_aliases_of(name))]


def invalid_backend_reason(name: str, valid: Iterable[str]) -> str:
    """Return the reason a call naming ``name`` is refused when only ``valid`` backends are accepted.

    Args:
        name (str): The name the caller passed.
        valid (Iterable[str]): The backends accepted there, in the order to list them.

    Returns:
        str: For example ``"invalid backend 'mock_metla'; valid backends: reference, mock_metal
            (aliases: mock-metal)"``.
    """
    listed = []
    for backend in valid:
        aliases = sorted(_aliases_of(backend))
        listed.append(f"{backend} (aliases: {', '.join(aliases)})" if aliases else backend)
    return f"invalid backend {name!r}; valid backends: {', '.join(listed)}"


def _aliases_of(backend: str) -> frozenset[str]:
    """Return the aliases of ``backend``, none for a name no backend has."""
    spec = _BACKENDS.get(backend)
    return spec.aliases if spec is not None else frozenset()


def backend_names() -> list[str]:
    """Return every registered backend name, ``reference`` first.

    Returns:
        list[str]: Backend names.
    """
    return [REFERENCE, *sorted(name for name in _BACKENDS if name != REFERENCE)]


def standalone_dir_name(backend: str) -> str:
    """Return the name of a toolkit's folder for ``backend``: ``standalone`` or ``standalone_<backend>``.

    Args:
        backend (str): Backend name.

    Returns:
        str: The folder name inside a toolkit directory.
    """
    return "standalone" if backend == REFERENCE else f"standalone_{backend}"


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
