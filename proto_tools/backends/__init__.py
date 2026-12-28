"""Execution backends: alternative engines a tool can run on alongside its reference implementation.

Every tool supports the ``reference`` backend (its upstream implementation). A tool config declares
its supported backends and their device kinds in ``supported_backend_devices`` and selects one via
``backend`` (leaving it ``None`` resolves the backend per call; see
:meth:`proto_tools.utils.base_config.BaseConfig.resolve_execution`). This module maintains the
registry of available backends, each described by a :class:`BackendSpec`.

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
    """Default hardware check for backends with no requirements beyond their supported device kinds."""
    return None


@dataclass(frozen=True)
class IncompatibleCombination:
    """Combination of field values that a backend does not support together.

    Matches a config when every listed field has one of its listed values. Declared on a config via
    ``backend_incompatible_combinations``. For a single field value that is unsupported on its own,
    use ``ConfigField(backend_incompatible_values=...)`` instead.

    Attributes:
        backend (str): Backend name, or ``"<backend>:<device kind>"`` to scope the rule to one build.
        values (dict[str, tuple[Any, ...]]): Mapping from field name to its incompatible values (must
            include at least two fields).
    """

    backend: str
    values: dict[str, tuple[Any, ...]]

    def __post_init__(self) -> None:
        """Validate that at least two fields are listed and each value set is a tuple."""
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
    """Specification for a registered execution backend.

    Attributes:
        name (str): Canonical identifier used in ``config.backend`` and ``PROTO_BACKEND``.
        label (str): Human-readable display name.
        description (str): Short summary of the backend.
        hardware_reason (Callable[[str], str | None]): Callback returning why this machine cannot run
            the backend on a local device string (e.g. ``"cuda:0"``), or ``None`` if supported.
        preferred_on (frozenset[str]): Platform keys (see :func:`platform_key`) where automatic
            backend resolution tries this backend before ``reference``.
        aliases (frozenset[str]): Alternative names accepted for this backend (e.g.
            ``"colabfold-metal"`` for ``"colabfold_metal"``).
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
    """Register an execution backend.

    Re-registering an identical spec is a no-op so modules can be re-imported safely (callables are
    compared by module and qualified name).

    Args:
        spec (BackendSpec): Backend specification to register.

    Raises:
        ValueError: If a different spec with the same name is already registered, if the name is not
            a valid lowercase identifier for directory and environment names, or if the name or an
            alias collides with an existing backend name or alias.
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
    """Return ``spec``'s field values, replacing callables with ``(module, qualname)`` tuples."""
    return tuple((value.__module__, value.__qualname__) if callable(value) else value for value in vars(spec).values())


def get_backend(name: str) -> BackendSpec:
    """Look up a registered backend by canonical name.

    Args:
        name (str): Canonical backend name.

    Returns:
        BackendSpec: Registered backend specification.

    Raises:
        ValueError: If no backend with that name is registered.
    """
    try:
        return _BACKENDS[name]
    except KeyError:
        raise ValueError(f"Unknown backend {name!r}; registered: {sorted(_BACKENDS)}") from None


def canonical_backend(name: str) -> str:
    """Resolve a backend alias to its canonical name, returning ``name`` unchanged if not an alias.

    Args:
        name (str): Backend name or alias.

    Returns:
        str: Canonical backend name.
    """
    return _ALIASES.get(name, name)


def backend_choices(backends: Iterable[str]) -> list[str]:
    """Return all accepted names for ``backends``: each canonical name followed by its aliases.

    Args:
        backends (Iterable[str]): Canonical backend names.

    Returns:
        list[str]: Canonical names in order, followed by each backend's sorted aliases.
    """
    names = list(backends)
    return names + [alias for name in names for alias in sorted(_aliases_of(name))]


def invalid_backend_reason(name: str, valid: Iterable[str]) -> str:
    """Format an error reason when ``name`` is not among the ``valid`` backends.

    Args:
        name (str): Backend name supplied by the caller.
        valid (Iterable[str]): Accepted canonical backend names, in display order.

    Returns:
        str: Message listing the valid backends and their aliases, e.g.
            ``"invalid backend 'mock_metla'; valid backends: reference, mock_metal (aliases: mock-metal)"``.
    """
    listed = []
    for backend in valid:
        aliases = sorted(_aliases_of(backend))
        listed.append(f"{backend} (aliases: {', '.join(aliases)})" if aliases else backend)
    return f"invalid backend {name!r}; valid backends: {', '.join(listed)}"


def _aliases_of(backend: str) -> frozenset[str]:
    """Return the aliases registered for ``backend``, or an empty frozenset if unregistered."""
    spec = _BACKENDS.get(backend)
    return spec.aliases if spec is not None else frozenset()


def backend_names() -> list[str]:
    """Return every registered backend name, ``reference`` first.

    Returns:
        list[str]: Backend names.
    """
    return [REFERENCE, *sorted(name for name in _BACKENDS if name != REFERENCE)]


def standalone_dir_name(backend: str) -> str:
    """Return a toolkit's standalone directory name for ``backend`` (``standalone`` or ``standalone_<backend>``).

    Args:
        backend (str): Canonical backend name.

    Returns:
        str: Directory name inside a toolkit folder.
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
