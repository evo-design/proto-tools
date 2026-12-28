"""Shared configuration models and field metadata for tools."""

import getpass
import json
import logging
import os
import random
import socket
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from functools import partial
from types import MappingProxyType
from typing import Any, ClassVar, NamedTuple, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    GetJsonSchemaHandler,
    ModelWrapValidatorHandler,
    PrivateAttr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic import Field as PydanticField
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from proto_tools.backends import (
    BACKEND_ENV_VAR,
    BACKEND_STRICT_ENV_VAR,
    REFERENCE,
    BackendDevices,
    BackendHardwareError,
    BackendUnavailableError,
    IncompatibleCombination,
    IncompatibleConfigSettingError,
    IncompatibleDeviceError,
    IncompatibleInputError,
    NoCompatibleBackendError,
    NoVisibleDeviceError,
    backend_choices,
    canonical_backend,
    get_backend,
    invalid_backend_reason,
    platform_key,
)
from proto_tools.utils.device import (
    ACCELERATOR_KINDS,
    GPUDevice,
    RemoteDevice,
    device_shortfall,
    is_remote_device,
    parse_device_string,
    visibility_note,
    wait_for_visible_gpus,
    with_kind,
)
from proto_tools.utils.entry_checks import entry_checks_are_skipped
from proto_tools.utils.file_inputs import coerce_path_field, coerce_path_values
from proto_tools.utils.platforms import verified_here
from proto_tools.utils.tool_io import (
    BaseToolInput,
    _extra_dict,
    _reject_removed_ui_kwargs,
    _require_title_and_description,
)

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 3600  # seconds (generous default; heavy GPU tools need headroom under load)
RANDOM_SEED_UPPER_BOUND = 2**31


# Set by an environment that hosts tools rather than running on a user's own machine. Read rather
# than sniffed from any one provider, so proto-tools stays unaware of which it is running on.
HOSTED_ENV_VAR = "PROTO_IS_HOSTED_ENV"


class Execution(NamedTuple):
    """Where a call runs, from :meth:`BaseConfig.resolve_execution`.

    Attributes:
        backend (str): The backend.
        device (str): The concrete device, e.g. ``"cuda:0"``, ``"mps"``, ``"cpu"`` or ``"modal"``.
        fell_back (bool): Whether a call left on its default device runs on cpu because no
            accelerator could take it.
    """

    backend: str
    device: str
    fell_back: bool = False


def _frozen_table(table: BackendDevices) -> BackendDevices:
    """Return ``supported_backend_devices`` with frozenset values, behind a read-only mapping."""
    return MappingProxyType({backend: frozenset(kinds) for backend, kinds in table.items()})


def _check_backend_table(name: str, table: BackendDevices) -> None:
    """Reject a ``supported_backend_devices`` that names an unregistered backend or an unknown, or no, kind.

    Args:
        name (str): The config class's name, for the message.
        table (BackendDevices): The table to check.

    Raises:
        TypeError: If the table has no ``reference`` key, names an unregistered backend, lists a kind
            that is neither ``cpu`` nor an accelerator kind, or gives a backend no kind.
    """
    if REFERENCE not in table:
        raise TypeError(f"{name}.supported_backend_devices must list {REFERENCE!r}")
    known = {"cpu", *ACCELERATOR_KINDS}
    for backend, kinds in table.items():
        try:
            get_backend(backend)
        except ValueError as exc:
            raise TypeError(f"{name}.supported_backend_devices: {exc}") from None
        if not kinds:
            raise TypeError(f"{name}.supported_backend_devices[{backend!r}] lists no device kind")
        if unknown := sorted(kinds - known):
            raise TypeError(
                f"{name}.supported_backend_devices[{backend!r}] lists {unknown}; device kinds are {sorted(known)}"
            )


def fold_seed(seed: int, low: int = 0, high: int = RANDOM_SEED_UPPER_BOUND) -> int:
    """Map a ``BaseConfig.seed`` into a backend's narrower seed range ``[low, high)``.

    ``BaseConfig.seed`` spans ``[0, 2**32)``, but some backends take only a signed 32-bit
    seed. Seeds already in range are returned unchanged and others wrap around
    deterministically, so call this where a tool resolves its seed and report the result.

    Args:
        seed (int): Configured seed.
        low (int): Smallest seed the backend accepts.
        high (int): One past the largest seed the backend accepts.

    Returns:
        int: A seed in ``[low, high)``.

    Examples:
        >>> fold_seed(2**31 + 5)  # 5
        >>> fold_seed(0, low=1)  # 2**31 - 1
    """
    return low + (seed - low) % (high - low)


def is_hosted_env() -> bool:
    """Whether this process hosts tools for someone else rather than running on their machine."""
    return os.environ.get(HOSTED_ENV_VAR, "") not in ("", "0")


# Overrides who a call says it is when reaching an external service. Unset derives the account and
# host, so one installation is distinguishable from another without anyone configuring anything.
CLIENT_IDENTITY_ENV_VAR = "PROTO_CLIENT_IDENTITY"


def client_identity() -> str:
    """Who is asking, for services that want callers to identify themselves.

    Derived where the call originates, not where it is sent. A hosted process runs on someone's
    behalf, so naming the container would attribute every user's traffic to one source — which is
    what the services asking for identification are trying to avoid.
    """
    configured = os.environ.get(CLIENT_IDENTITY_ENV_VAR, "").strip()
    if configured:
        return configured
    try:
        return f"{getpass.getuser()}@{socket.gethostname()}"
    except Exception:  # an account this process cannot name is not a failure
        return "unknown"


# Payload key carrying framework state across a process boundary. Stripped before validation,
# so a config crossing to a remote worker never presents it as a field.
INTERNAL_STATE_KEY = "_proto_internal"

# ``id()`` of every config frozen for the duration of an in-flight ``preprocess`` call. A
# ContextVar so concurrent per-chunk preprocess in worker threads each guard their own config.
_preprocess_frozen: ContextVar[frozenset[int]] = ContextVar("_preprocess_frozen", default=frozenset())


class PerBackend:
    """A :func:`ConfigField` default that differs by backend. Use it only when no one default runs on every backend.

    A field left unset takes the default of the backend the call runs on. A backend the mapping
    does not name takes ``reference``'s. A value the caller sets is never replaced. The toolkit's
    ``## Backend Differences`` must name the field.

    Usage:
        model: str = ConfigField(default=PerBackend({REFERENCE: "v1", COLABFOLD: "v2"}), ...)
    """

    def __init__(self, values: Mapping[str, Any]) -> None:
        """Store each backend's default.

        Args:
            values (Mapping[str, Any]): The default for each backend that has its own, keyed by
                backend name.

        Raises:
            TypeError: If ``values`` has no ``reference`` key.
        """
        if REFERENCE not in values:
            raise TypeError(f"PerBackend: a default for {REFERENCE!r} is required, got {sorted(values)}")
        self.values: Mapping[str, Any] = MappingProxyType(dict(values))


def ConfigField(
    default: Any = ...,
    *,
    title: str | None = None,
    description: str | None = None,
    reload_on_change: bool | tuple[str, ...] = False,
    include_in_key: bool = True,
    credential: str | None = None,
    backend_incompatible_values: dict[str, tuple[Any, ...]] | None = None,
    ignored_by: tuple[str, ...] = (),
    **kwargs: Any,
) -> Any:
    """Define a config field and add its framework metadata to ``json_schema_extra``.

    Args:
        default (Any): Default value. Use ``...`` for required fields, and :class:`PerBackend` for a
            default that differs by backend.
        title (str | None): Short user-readable title; must be a non-empty string.
        description (str | None): Field description; must be a non-empty string.
        reload_on_change (bool | tuple[str, ...]): If True, changing this field between persistent
            worker calls triggers a subprocess restart. A tuple of backend names restarts only those
            backends' workers, for a field one backend bakes into its loaded model and another
            takes per call.
        include_in_key (bool): If False, field is excluded from tool cache key
            generation. Fields that don't affect computation results (device,
            verbose, timeout) should set this to False.
        credential (str | None): Marks the field as a credential (an API key, or a contact
            email sent with requests) and names the environment variable it falls back to.
            A value set in the config takes precedence. A blank value counts as unset. The
            field defaults from the environment, never enters the cache key, and is left
            out of ``repr``. Anything that persists or displays configs should drop it.
        backend_incompatible_values (dict[str, tuple[Any, ...]] | None): For each backend with a
            conflict, the values of this field it does not implement. A key is a backend name
            (``"colabfold"``), or a backend and device kind (``"colabfold:mps"``) for a value only
            that build lacks. Any listed value makes that backend incompatible with the config (see
            :meth:`BaseConfig.incompatible_backend_reason`).
        ignored_by (tuple[str, ...]): Backends on which this field does nothing. Only for a field
            that cannot change the result, such as a worker count. A call that sets it and runs on
            one of them logs a debug message.
        kwargs: All other standard Pydantic Field arguments.

    Usage:
        param: int = ConfigField(default=42, title="Param", description="...")
    """
    _require_title_and_description("ConfigField", title, description)
    _reject_removed_ui_kwargs("ConfigField", kwargs)
    json_schema_extra = kwargs.get("json_schema_extra", {})

    if not isinstance(reload_on_change, bool | tuple):
        raise TypeError(
            f"ConfigField: reload_on_change must be a bool or a tuple of backend names, got {reload_on_change!r}"
            " (a one-value tuple needs a trailing comma)"
        )
    json_schema_extra["reload_on_change"] = (
        reload_on_change if isinstance(reload_on_change, bool) else list(reload_on_change)
    )
    json_schema_extra["include_in_key"] = include_in_key
    json_schema_extra["_field_type"] = "ConfigField"
    if credential is not None:
        if default is not ... or "default_factory" in kwargs:
            raise TypeError(f"ConfigField: a credential defaults from ${credential}; do not pass a default")
        json_schema_extra["credential"] = credential
        json_schema_extra["include_in_key"] = False
        kwargs["default_factory"] = partial(_credential_from_env, credential)
        kwargs.setdefault("repr", False)
        description = f"{description} Falls back to ${credential}."
    if backend_incompatible_values is not None:
        for key, values in backend_incompatible_values.items():
            if not isinstance(values, tuple):
                raise TypeError(
                    f"ConfigField: backend_incompatible_values[{key!r}] must be a tuple, got {values!r}"
                    " (a one-value tuple needs a trailing comma)"
                )
        json_schema_extra["backend_incompatible_values"] = {
            backend: list(values) for backend, values in backend_incompatible_values.items()
        }

    if isinstance(default, PerBackend):
        json_schema_extra["backend_defaults"] = dict(default.values)
        default = default.values[REFERENCE]

    if not isinstance(ignored_by, tuple):
        raise TypeError(
            f"ConfigField: ignored_by must be a tuple of backend names, got {ignored_by!r}"
            " (a one-value tuple needs a trailing comma)"
        )
    if ignored_by:
        json_schema_extra["ignored_by"] = list(ignored_by)

    kwargs["json_schema_extra"] = json_schema_extra

    return PydanticField(default, title=title, description=description, **kwargs)


def _listed(value: Any, values: Iterable[Any]) -> bool:
    """Return whether ``value`` is among ``values``, without ``True`` matching ``1`` or ``False`` matching ``0``."""
    return any(value == other and isinstance(value, bool) == isinstance(other, bool) for other in values)


def _conflict_reason(settings: dict[str, Any], backend: str, kind: str | None) -> str:
    """Return the refusal reason for settings a marker or combination lists, naming the backend and any build."""
    named = " with ".join(f"{name}={value!r}" for name, value in settings.items())
    build = f" on {kind}" if kind is not None else ""
    return f"{named} is not implemented for backend {backend!r}{build}"


_ENV_BACKEND_WARNED: set[tuple[str | None, str]] = set()


def _warn_once(tool: str | None, backend: str, reason: str) -> None:
    """Warn once per tool and backend that ``PROTO_BACKEND`` was passed over, and why."""
    if (tool, backend) not in _ENV_BACKEND_WARNED:
        _ENV_BACKEND_WARNED.add((tool, backend))
        logger.warning("%s: %s; resolving the backend automatically", tool, reason)


def _credential_from_env(env_var: str) -> str | None:
    """Read a credential's fallback from the environment, treating a blank value as unset."""
    return os.environ.get(env_var, "").strip() or None


class BaseConfig(BaseModel):
    """Base configuration class for consistent behavior across all configs (tools, constraints, and generators).

    Attributes:
        verbose (int): Verbosity level (0=quiet, 1=info, 2=debug, 3=raw subprocess stderr).
            ``True`` is coerced to ``1`` and ``False`` to ``0``.
        device (str): Device to run the tool on.
        timeout (int | None): Maximum execution time in seconds, not counting time spent while a
            weights download keeps progressing. ``None`` waits indefinitely.
        seed (int | None): Random seed. When set, tools run reproducibly up to small
            GPU float noise (see ``BaseToolOutput.approx_equal``), and the seed
            participates in cache keys. When None, cacheable seed-sensitive tools
            skip cache until seeded.
        backend (str | None): The backend to run on, a key of ``supported_backend_devices``. ``None``
            resolves per call (see :meth:`resolve_execution`). Part of the cache key, so results from
            different backends never share an entry. See ``notes/backends.md``.
        supported_backend_devices (ClassVar[BackendDevices]): Each backend this tool
            implements, with the device kinds it runs on there. Its order is the order backends
            preferred on this platform are tried in.
        backend_incompatible_combinations (ClassVar[tuple[IncompatibleCombination, ...]]): Field
            values a backend does not implement together.

    Properties:
        gpus_per_instance: Number of GPUs each worker needs. Default is
            derived from the ``device`` field via :func:`parse_device_string`
            (``cpu`` → 0, ``cuda`` / ``cuda:N`` → 1, ``cudaxN`` / multi → N,
            ``modal`` → 1). Override in tool configs where GPU need is
            decoupled from the device string — e.g. a large checkpoint that
            needs 2 GPUs regardless of input device, or a tool with a
            separate ``use_gpu`` flag toggling real GPU work. ``ToolPool``
            reads this at dispatch time to group devices into worker slots.
        cpus_per_instance: Per-instance CPU consumption — drives ToolPool's
            CPU fan-out. See the property's own docstring below for full
            semantics.

    Methods:
        effective_timeout: Timeout the framework enforces. Override when the cap depends on other fields.

    Example:
        >>> class MyToolConfig(BaseConfig):
        ...     param1: int
        ...     param2: str

        Multi-GPU override::

            class Evo2Config(BaseConfig):
                checkpoint: str = ConfigField(default="7b")

                @property
                def gpus_per_instance(self) -> int:
                    return 4 if self.checkpoint == "40b" else 1
    """

    model_config = ConfigDict(
        extra="forbid",  # Reject unknown fields
        validate_assignment=True,  # Validate on field updates
        use_enum_values=True,  # Serialize enums as values
        validate_default=True,  # Validate default values
    )

    # The tool this config belongs to, stamped by ``ToolRegistry.register``; ``None`` until registered.
    tool_key: ClassVar[str | None] = None

    supported_backend_devices: ClassVar[BackendDevices] = _frozen_table({REFERENCE: {"cpu"}})
    backend_incompatible_combinations: ClassVar[tuple[IncompatibleCombination, ...]] = ()

    # True once ``preprocess`` has run for this call. Private rather than a field: it describes
    # what the framework has already done, not anything a caller chooses, so it stays out of the
    # published schema, out of the cache key, and out of the constructor.
    _preprocess_completed: bool = PrivateAttr(default=False)

    # Who asked for this call, when it came from somewhere else. ``None`` on the machine that
    # originated it, where the identity is derived instead.
    _client_identity: str | None = PrivateAttr(default=None)

    # Where a remote worker should stream this call's log output, and from what level. ``None``
    # disables streaming, which is what a caller who is not watching a spinner wants.
    _progress_partition: str | None = PrivateAttr(default=None)
    _progress_level: int = PrivateAttr(default=logging.INFO)

    # The hand-off record of a call preprocessed in another container, which the GPU call checks
    # for a cancel before it runs. Set only by that container's payload, so never sent onward.
    _handoff_key: str | None = PrivateAttr(default=None)

    verbose: int = ConfigField(
        title="Verbose",
        default=0,
        ge=0,
        le=3,
        description="Verbosity level (0=quiet, 1=info, 2=debug, 3=raw subprocess stderr). True→1, False→0.",
        include_in_key=False,
    )

    # If a nested config leaves one of these fields unset, it inherits the value from its parent.
    # A nested config is part of one call, so settings that describe how that call should be
    # carried out belong to the whole tree rather than to whichever config was named directly.
    INHERITED_BY_NESTED_CONFIGS: ClassVar[tuple[str, ...]] = ("verbose",)

    @model_validator(mode="before")
    @classmethod
    def _accept_path_objects(cls, data: Any) -> Any:
        """Accept a ``Path`` wherever a field takes a path as a ``str``."""
        return coerce_path_values(cls, data)

    @model_validator(mode="after")
    def _inherit_fields_into_nested_configs(self) -> "BaseConfig":
        """Push :attr:`INHERITED_BY_NESTED_CONFIGS` down to nested configs that left them unset.

        ``Boltz2Config(verbose=2)`` makes its MMseqs2 search verbose too, while a nested config
        that names its own value keeps it. Values are written straight into the instance so the
        nested config stays recorded as unset, letting a later change to the outer value flow
        through again.
        """
        for nested in _reachable_configs(self):
            if nested is self:
                continue
            for name in self.INHERITED_BY_NESTED_CONFIGS:
                if name in type(nested).model_fields and name not in nested.model_fields_set:
                    nested.__dict__[name] = getattr(self, name)
        return self

    @model_validator(mode="wrap")
    @classmethod
    def _restore_internal_state(cls, data: Any, handler: ModelWrapValidatorHandler["BaseConfig"]) -> "BaseConfig":
        """Rebuild framework state carried in ``INTERNAL_STATE_KEY`` by :meth:`to_transport_dict`.

        The key is removed before validation so ``extra="forbid"`` never sees it, which lets a
        payload cross a process boundary without the receiving side needing to know about it.
        """
        internal: dict[str, Any] | None = None
        if isinstance(data, dict) and INTERNAL_STATE_KEY in data:
            raw = data[INTERNAL_STATE_KEY]
            internal = raw if isinstance(raw, dict) else None
            data = {k: v for k, v in data.items() if k != INTERNAL_STATE_KEY}
        config = handler(data)
        if internal:
            config._preprocess_completed = bool(internal.get("preprocess_completed", False))
            config._client_identity = internal.get("client_identity")
            config._progress_partition = internal.get("progress_partition")
            config._progress_level = int(internal.get("progress_level", logging.INFO))
            config._handoff_key = internal.get("handoff")
        return config

    def to_transport_dict(self, **dump_kwargs: Any) -> dict[str, Any]:
        """Serialize for dispatch to another process, including framework state.

        Use this instead of :meth:`model_dump` for remote dispatch so the worker
        knows preprocessing is complete. Keeping this separate from the model
        serializer prevents framework state from changing :meth:`cache_key`.
        A sender using ``model_dump`` sends no state, so the worker preprocesses
        the inputs again.

        Args:
            dump_kwargs (Any): Passed to :meth:`model_dump`, letting each transport keep its own
                serialization. Defaults to ``mode="json"``.

        Returns:
            dict[str, Any]: The dumped config, carrying ``INTERNAL_STATE_KEY`` when state is set.
        """
        data = self.model_dump(**{"mode": "json", **dump_kwargs})
        # Always sent, so a hosted process can say who it is acting for; the receiver strips the
        # envelope before validation, so a field it does not recognise costs nothing.
        data[INTERNAL_STATE_KEY] = {
            "preprocess_completed": self._preprocess_completed,
            "client_identity": self._client_identity or client_identity(),
        }
        # Only sent when the caller asked for it. A worker predating the key ignores it, and a
        # worker that understands it streams nothing when it is absent.
        if self._progress_partition:
            data[INTERNAL_STATE_KEY]["progress_partition"] = self._progress_partition
            data[INTERNAL_STATE_KEY]["progress_level"] = self._progress_level
        return data

    @classmethod
    def reload_fields(cls, backend: str = REFERENCE) -> set[str] | None:
        """Return the field names whose change restarts ``backend``'s persistent worker.

        Those are the fields marked ``reload_on_change=True``, and the ones marked with a tuple of
        backends that names ``backend``. A subclass may instead return worker-payload keys derived
        from its fields, or ``None`` when its calls run on a persistent worker in any reload state,
        so they neither restart the worker nor change the tracked values.
        """
        fields = set()
        for name, info in cls.model_fields.items():
            marked = _extra_dict(info).get("reload_on_change", False)
            if marked is True or (marked and backend in marked):
                fields.add(name)
        return fields

    def ignored_settings(self, backend: str) -> list[str]:
        """Return the fields this config sets that ``backend`` ignores (``ignored_by``), sorted."""
        fields = type(self).model_fields
        return sorted(
            name for name in self.model_fields_set if backend in _extra_dict(fields[name]).get("ignored_by", ())
        )

    @classmethod
    def cache_exclude_fields(cls) -> set[str]:
        """Return field names marked with ``include_in_key=False``."""
        return {name for name, info in cls.model_fields.items() if not _extra_dict(info).get("include_in_key", True)}

    @classmethod
    def credential_fields(cls) -> set[str]:
        """Return the names of fields marked as credentials."""
        return {name for name, info in cls.model_fields.items() if _extra_dict(info).get("credential")}

    def cache_key(self) -> str:
        """Deterministic string for cache key generation, excluding non-key fields at every level.

        Nested configs are excluded field by field like the outer one, so a setting that does not
        change the result (``verbose``, ``device``, ``timeout``) never splits the cache, whether it
        sits on this config or on one nested inside it. The one exception is a backend built for
        several accelerator kinds: its builds' results differ, so the device kind joins the key.
        """
        model_dict = self.model_dump(exclude_none=True, exclude=_cache_exclude_map(self))
        if (build := self._build_kind()) is not None:
            model_dict["build"] = build
        return json.dumps(model_dict, sort_keys=True, default=str)

    def _build_kind(self) -> str | None:
        """Return the device kind naming this config's build, or None for a single-build backend."""
        kinds = self.supported_backend_devices.get(self.backend or "", ())
        if sum(kind in kinds for kind in ACCELERATOR_KINDS) < 2:
            return None
        kind = parse_device_string(self.device).kind
        return kind if kind in kinds else None

    device: str = ConfigField(
        title="Device",
        default="cpu",
        description="Device to run the tool on (e.g., 'cpu', 'gpu', 'gpu:0', 'cuda', 'mps', 'modal')",
        include_in_key=False,
    )

    timeout: int | None = ConfigField(
        title="Timeout",
        default=DEFAULT_TIMEOUT,
        ge=1,
        description="Max seconds of execution, not counting weight downloads that keep progressing. None: no limit.",
        include_in_key=False,
    )

    seed: int | None = ConfigField(
        title="Random Seed",
        default=None,
        ge=0,
        lt=2**32,
        description="Random seed for reproducible results. Some cacheable tools gate cache on this field.",
        include_in_key=True,
    )

    backend: str | None = ConfigField(
        default=None,
        title="Execution Backend",
        description="Engine to run on: 'reference' (upstream code), another listed backend, or None (auto).",
    )

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        """List the backends as the choices of ``backend``, and export the device table, so schema readers see what the tool takes."""
        json_schema = handler.resolve_ref_schema(handler(core_schema))
        for option in json_schema.get("properties", {}).get("backend", {}).get("anyOf", []):
            if option.get("type") == "string":
                option["enum"] = backend_choices(cls.supported_backend_devices)
        # Sorted, since a frozenset's order depends on PYTHONHASHSEED
        json_schema["supported_backend_devices"] = {
            backend: sorted(kinds) for backend, kinds in cls.supported_backend_devices.items()
        }
        if cls.backend_incompatible_combinations:
            json_schema["backend_incompatible_combinations"] = [
                {"backend": c.backend, "values": {name: list(options) for name, options in c.values.items()}}
                for c in cls.backend_incompatible_combinations
            ]
        return json_schema

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Freeze and check ``supported_backend_devices``, and reject a combination naming no field of this config."""
        super().__pydantic_init_subclass__(**kwargs)
        if "supported_backend_devices" in vars(cls):
            cls.supported_backend_devices = _frozen_table(cls.supported_backend_devices)
            _check_backend_table(cls.__name__, cls.supported_backend_devices)
        for name, info in cls.model_fields.items():
            defaults = _extra_dict(info).get("backend_defaults", {})
            if unknown := sorted(set(defaults) - set(cls.supported_backend_devices)):
                raise TypeError(f"{cls.__name__}.{name}: PerBackend names {unknown}, not backends of this tool")
        for combination in cls.backend_incompatible_combinations:
            if unknown := sorted(set(combination.values) - set(cls.model_fields)):
                raise TypeError(
                    f"{cls.__name__}: IncompatibleCombination({combination.backend!r}) names no field {unknown}"
                )

    def _backend_default_values(self, backend: str) -> dict[str, Any]:
        """Return ``backend``'s default for each unset :class:`PerBackend` field that does not hold it."""
        values = {}
        for name, info in type(self).model_fields.items():
            defaults = _extra_dict(info).get("backend_defaults")
            if defaults and name not in self.model_fields_set:
                value = defaults.get(backend, defaults[REFERENCE])
                if getattr(self, name) != value:
                    values[name] = value
        return values

    def with_backend_defaults(self, backend: str) -> Self:
        """Return this config with each unset :class:`PerBackend` field holding ``backend``'s default.

        The fields stay recorded as unset, so a later call for another backend takes that backend's.

        Args:
            backend (str): The backend the call runs on.

        Returns:
            Self: This config when nothing changes, else a copy.
        """
        if not (values := self._backend_default_values(backend)):
            return self
        bound = self.model_copy()
        bound.__dict__.update(values)
        return bound

    def _settings_conflict(self, backend: str, device: str) -> tuple[dict[str, Any], str | None] | None:
        """Return the settings the first marker or combination refusing ``backend`` on ``device`` names.

        Returns the refused field values with the device kind of a build-specific key, or None.
        """
        kind = parse_device_string(device).kind
        keys: dict[str, str | None] = {backend: None}
        # An unresolved "gpu" names no build yet; resolve_execution checks the resolved kind's keys
        if kind != "gpu":
            keys[f"{backend}:{kind}"] = kind
        for name, info in type(self).model_fields.items():
            marker = _extra_dict(info).get("backend_incompatible_values", {})
            for key, build in keys.items():
                if _listed(value := getattr(self, name), marker.get(key, ())):
                    return {name: value}, build
        for combination in self.backend_incompatible_combinations:
            values = combination.values
            if combination.backend in keys and all(_listed(getattr(self, n), values[n]) for n in values):
                return {name: getattr(self, name) for name in values}, keys[combination.backend]
        return None

    def incompatible_backend_reason(self, backend: str, device: str) -> str | None:
        """Return why this config cannot run on ``backend`` and ``device``, or None if it can.

        The base reads the ``backend_incompatible_values`` markers of :func:`ConfigField` and the
        ``backend_incompatible_combinations``. Override only for a rule those cannot list, such as a
        range, returning ``super().incompatible_backend_reason(backend, device)`` when the override
        has no objection. Phrase the reason as the base does, naming the backend.

        Args:
            backend (str): A key of ``supported_backend_devices``.
            device (str): The call's device; its kind selects build-specific keys.

        Returns:
            str | None: The reason, naming the settings at fault and the backend, or None.
        """
        if (conflict := self._settings_conflict(backend, device)) is None:
            return None
        settings, build = conflict
        return _conflict_reason(settings, backend, build)

    def invalid_input_reason(self, inputs: BaseToolInput) -> str | None:  # noqa: ARG002
        """Return why ``(inputs, self)`` is invalid regardless of backend or device, or None.

        Use this for universal call-level rules that depend on both the inputs and the config
        regardless of where the call runs (for example, an explicit checkpoint's hard token cap).
        Every entry point runs it once before backend resolution, remote dispatch, or ``preprocess``
        and raises a plain :class:`ValueError` (never a :class:`BackendUnavailableError`, never
        triggering ``cpu_fallback``). Override it to add a rule, chaining to
        ``super().invalid_input_reason(inputs)`` when the override has no objection.

        Rules that depend on ``backend`` or ``device`` belong on
        :meth:`incompatible_input_reason` instead.

        Args:
            inputs (BaseToolInput): The call's inputs, the whole batch.

        Returns:
            str | None: The reason the call is invalid, or None.
        """
        return None

    def incompatible_input_reason(self, inputs: BaseToolInput, backend: str, device: str) -> str | None:  # noqa: ARG002
        """Return why this call's inputs cannot run on ``backend`` and ``device``, or None if they can.

        The counterpart of :meth:`incompatible_backend_reason` for a backend- or device-specific
        rule whose subject is in the inputs rather than the settings: a residue one build tokenises
        wrongly, or a ``PerBackend`` default checkpoint's token cap. Rules that fail identically on
        every backend and device belong on :meth:`invalid_input_reason` instead. The base has no
        such rule. Override it to add one, returning
        ``super().incompatible_input_reason(inputs, backend, device)`` when the override has no
        objection, and phrase the reason as the settings refusals do, naming the backend and what
        in the inputs is at fault.

        Every entry point asks this before it dispatches any of the batch, so the whole call is
        refused rather than the item that happens to break the rule. Where the backend is not
        explicit, a refusal here only passes that candidate over, so a sister backend that can run
        the call still takes it.

        Args:
            inputs (BaseToolInput): The call's inputs, the whole batch.
            backend (str): A key of ``supported_backend_devices``.
            device (str): The concrete device the call would run on.

        Returns:
            str | None: The reason, naming the backend and what is at fault, or None.
        """
        return None

    def _input_refusal(self, inputs: BaseToolInput | None, backend: str, device: str) -> IncompatibleInputError | None:
        """Return why this call's inputs cannot use ``backend`` on ``device``, or None.

        ``inputs`` is None where the question is asked in the abstract, with no call in hand, and
        nothing is refused then. Inside
        :func:`~proto_tools.utils.entry_checks.entry_checks_skipped` nothing is refused either.
        """
        if inputs is None or entry_checks_are_skipped():
            return None
        # An unset PerBackend field is judged by the default it would take on this backend
        config = self.with_backend_defaults(backend)
        if (reason := config.incompatible_input_reason(inputs, backend, device)) is not None:
            return IncompatibleInputError(type(self).tool_key, backend, reason)
        return None

    def _setting_refusal(self, backend: str, device: str) -> BackendUnavailableError | None:
        """Return why this config's settings cannot use ``backend`` on ``device``, or None."""
        tool = type(self).tool_key
        if backend not in self.supported_backend_devices:
            return BackendUnavailableError(
                tool, backend, invalid_backend_reason(backend, self.supported_backend_devices)
            )
        # An unset PerBackend field is judged by the default it would take on this backend
        config = self.with_backend_defaults(backend)
        if (reason := config.incompatible_backend_reason(backend, device)) is not None:
            conflict = config._settings_conflict(backend, device)
            # An override's own reason may span settings no marker lists, so only a listed refusal carries them.
            settings = None
            if conflict is not None and reason == _conflict_reason(conflict[0], backend, conflict[1]):
                settings = conflict[0]
            return IncompatibleConfigSettingError(tool, backend, reason, settings=settings)
        return None

    def _backend_refusal(self, backend: str, device: str) -> BackendUnavailableError | None:
        """Return why a call with this config cannot run on ``backend`` and the concrete ``device``, or None."""
        if (refusal := self._setting_refusal(backend, device) or self._device_refusal(backend, device)) is not None:
            return refusal
        if (reason := get_backend(backend).hardware_reason(device)) is not None:
            return BackendHardwareError(
                type(self).tool_key, backend, f"backend {backend!r} cannot run on this machine: {reason}"
            )
        return None

    def _device_refusal(self, backend: str, device: str) -> IncompatibleDeviceError | None:
        """Return why ``backend`` does not run on ``device``'s kind for this tool, or None."""
        kinds = self.supported_backend_devices[backend]
        kind = parse_device_string(device).kind
        # "gpu" is a request for any accelerator kind, so a backend on at least one satisfies it
        if kind in kinds or (kind == "gpu" and kinds & set(ACCELERATOR_KINDS)):
            return None
        wanted = "a GPU" if kind == "gpu" else kind
        reason = f"backend {backend!r} runs on {', '.join(sorted(kinds))}, not {wanted}"
        return IncompatibleDeviceError(type(self).tool_key, backend, reason, device=device)

    def _place(self, backend: str, device: str, visible: Callable[[str], list[GPUDevice]]) -> str:
        """Return the concrete device ``backend`` runs ``device`` on here.

        A ``gpu`` form takes the first kind of the backend's table that is visible here, in
        ``ACCELERATOR_KINDS`` order. A concrete accelerator kind must be in the table and visible.
        Either way the visible count must cover the request.

        Raises:
            BackendUnavailableError: If the table lacks the kind, or too few devices are visible.
        """
        spec = parse_device_string(device)
        if spec.kind not in ("gpu", *ACCELERATOR_KINDS):
            return device
        if (refusal := self._device_refusal(backend, device)) is not None:
            raise refusal
        tool = type(self).tool_key
        listed = [kind for kind in ACCELERATOR_KINDS if kind in self.supported_backend_devices[backend]]
        kinds = listed if spec.kind == "gpu" else [spec.kind]
        kind = next((kind for kind in kinds if visible(kind)), kinds[0])
        if (shortfall := device_shortfall(device, len(visible(kind)))) is not None:
            checked = "/".join(kinds)
            note = f" ({note})" if (note := visibility_note(kinds)) else ""
            reason = f"backend {backend!r} runs on {checked}, and {shortfall} here{note}"
            raise NoVisibleDeviceError(tool, backend, reason, device=device, kinds=tuple(kinds))
        return with_kind(device, kind) if spec.kind == "gpu" else device

    def _env_backend(self) -> str | None:
        """Return the backend ``PROTO_BACKEND`` names, or is an alias of, when ``backend`` is unset and this tool has it.

        Returns None otherwise.

        Raises:
            ValueError: If ``PROTO_BACKEND`` names no registered backend.
        """
        name = canonical_backend(os.environ.get(BACKEND_ENV_VAR, "").strip())
        if self.backend is not None or not name:
            return None
        get_backend(name)
        if name in self.supported_backend_devices:
            return name
        _warn_once(type(self).tool_key, name, f"{BACKEND_ENV_VAR}={name!r} is not a backend of this tool")
        return None

    def _candidates(self) -> list[str]:
        """Return the backends a call tries, in order: explicit, or else preferred here, then ``reference``.

        Without an explicit backend, those whose environment is verified on this platform go first,
        each group keeping that order.
        """
        if self.backend is not None:
            return [self.backend]
        here = platform_key()
        automatic = [name for name in self.supported_backend_devices if here in get_backend(name).preferred_on]
        automatic = list(dict.fromkeys([*automatic, REFERENCE]))
        verified = [name for name in automatic if verified_here(type(self).tool_key, name)]
        return verified + [name for name in automatic if name not in verified]

    def _resolve_on(
        self,
        candidates: list[str],
        device: str,
        visible: Callable[[str], list[GPUDevice]],
        *,
        strict: bool,
        refused: dict[str, BackendUnavailableError] | None = None,
        inputs: BaseToolInput | None = None,
    ) -> tuple[str, str]:
        """Return the first of ``candidates`` that runs the call on ``device``, with the concrete device.

        ``strict`` raises the first refusal, as for a backend the caller chose. ``refused`` holds
        backends already passed over, which a :class:`NoCompatibleBackendError` lists first.
        ``inputs`` are the call's, for :meth:`incompatible_input_reason`; None asks in the abstract.
        """
        refusals = dict(refused or {})
        for name in candidates:
            refusal = self._setting_refusal(name, device)
            if refusal is None:
                try:
                    target = self._place(name, device, visible)
                except BackendUnavailableError as placement:
                    refusal = placement
                else:
                    # Last, since it is the only one that reads the inputs, and a refusal must name
                    # the device the call would really have run on.
                    refusal = self._backend_refusal(name, target) or self._input_refusal(inputs, name, target)
                    if refusal is None:
                        return name, target
            if strict:
                raise refusal
            logger.debug("Not resolving to backend %r: %s", name, refusal.reason)
            refusals[name] = refusal
        raise NoCompatibleBackendError(type(self).tool_key, refusals)

    def resolve_execution(self, device: str, *, cpu_fallback: bool, inputs: BaseToolInput | None = None) -> Execution:
        """Return the backend and concrete device a call with this config runs on.

        A remote device runs the explicit ``backend``, or ``reference`` when it is unset. Locally an
        unset ``backend`` takes ``PROTO_BACKEND`` when this tool has that backend; if it cannot run the
        call, a warning names why and resolution continues as if it were unset, unless
        ``PROTO_BACKEND_STRICT=1``, which raises its refusal instead. Otherwise the
        candidates are the explicit ``backend`` alone, or else the backends preferred on this
        platform, then ``reference``, with those whose environment is verified on this platform moved
        ahead of the rest. For each one, the device's kind is resolved
        against that backend's table and the devices visible here: a ``gpu`` form takes the first
        listed kind that is visible, and a concrete kind must be listed and visible. The first
        candidate whose settings, device, hardware and input checks pass wins.

        When none passes and ``cpu_fallback`` is set, the same candidates are tried on ``cpu``,
        unless the GPU attempt failed due to an :class:`IncompatibleInputError` (a candidate placed
        a GPU and refused the inputs).

        Args:
            device (str): The call's device, e.g. ``"gpu"``, ``"mps"``, ``"cuda:0"`` or ``"modal"``.
            cpu_fallback (bool): Whether the call left ``device`` on its default, so it may run on
                cpu when no accelerator can take it.
            inputs (BaseToolInput | None): The call's inputs, consulted by
                :meth:`incompatible_input_reason`. None asks which backend this config resolves to
                with no call in hand, and no input rule is then applied.

        Returns:
            Execution: The backend, the device, and whether it fell back to cpu.

        Raises:
            ValueError: If ``PROTO_BACKEND`` names no registered backend.
            BackendUnavailableError: If the explicit backend, or a strict ``PROTO_BACKEND``, cannot
                run the call (a subclass names why, :class:`NoVisibleDeviceError` when its kinds are
                not visible here), or
                :class:`NoCompatibleBackendError` if no candidate can.
        """
        if is_remote_device(device):
            return Execution(self.backend or REFERENCE, device)
        seen: dict[str, list[GPUDevice]] = {}

        def visible(kind: str) -> list[GPUDevice]:
            if kind not in seen:
                seen[kind] = wait_for_visible_gpus(kind)
            return seen[kind]

        def resolve(
            candidates: list[str], *, strict: bool, refused: dict[str, BackendUnavailableError] | None = None
        ) -> Execution:
            def on(target: str) -> tuple[str, str]:
                return self._resolve_on(candidates, target, visible, strict=strict, refused=refused, inputs=inputs)

            try:
                return Execution(*on(device))
            except BackendUnavailableError as refusal:
                if not cpu_fallback or parse_device_string(device).kind == "cpu" or _has_input_refusal(refusal):
                    raise
                try:
                    placed = on("cpu")
                except BackendUnavailableError as cpu_refusal:
                    raise cpu_refusal from refusal
                return Execution(*placed, fell_back=True)

        refused: dict[str, BackendUnavailableError] = {}
        if (requested := self._env_backend()) is not None:
            try:
                return resolve([requested], strict=True)
            except BackendUnavailableError as refusal:
                if os.environ.get(BACKEND_STRICT_ENV_VAR) == "1":
                    raise
                reason = f"{BACKEND_ENV_VAR}={requested!r} cannot run this call: {refusal.reason}"
                _warn_once(type(self).tool_key, requested, reason)
                refused[requested] = refusal
        candidates = [name for name in self._candidates() if name not in refused]
        return resolve(candidates, strict=self.backend is not None, refused=refused)

    @staticmethod
    def get_random_int() -> int:
        """Return a fresh random int in ``[0, 2**31)`` for seeding RNGs.

        Use as a fallback when downstream code requires a concrete int seed:
        ``config.seed if config.seed is not None else config.get_random_int()``.
        """
        return random.randint(0, RANDOM_SEED_UPPER_BOUND - 1)  # noqa: S311 -- not for cryptographic use

    def derive_per_item_seeds(self, n_items: int) -> list[int]:
        """Return ``n_items`` distinct seeds derived from ``self.seed`` (or a fresh random base when unseeded)."""
        base = self.seed if self.seed is not None else self.get_random_int()
        rng = random.Random(base)  # noqa: S311 -- non-cryptographic
        return [rng.randint(0, RANDOM_SEED_UPPER_BOUND - 1) for _ in range(n_items)]

    @property
    def gpus_per_instance(self) -> int:
        """Number of GPUs each ToolPool worker needs for this configuration.

        ToolPool reads this at dispatch time to group its device list into
        worker slots. For example, with ``gpus=["cuda:0", "cuda:1",
        "cuda:2", "cuda:3"]`` and ``gpus_per_instance == 2``, ToolPool
        creates 2 workers: one on ``cuda:0,cuda:1`` and one on
        ``cuda:2,cuda:3``. A return of ``0`` declares the tool doesn't use
        the pool's GPUs at all (CPU-only); ToolPool then either fans out
        across CPU workers (if ``cpus_per_instance`` is a positive int) or
        dispatches as a single direct call (if ``cpus_per_instance`` is ``None``).

        Default is derived from ``self.device`` via :func:`parse_device_string`:
            - ``"cpu"`` → 0 (no GPUs needed)
            - ``"gpu"`` / ``"cuda"`` / ``"mps"`` / ``"gpu:N"`` → 1
            - ``"gpuxN"`` / ``"cudaxN"`` / ``"gpu:0,1"`` → N
            - ``"modal"`` → 1 (remote dispatch happens before pool partitioning)

        Override in subclasses when GPU need is decoupled from the device
        string — e.g. a model whose large checkpoint needs 4 GPUs regardless
        of input device, or a tool that toggles real GPU use via a separate
        config flag (a config that ignores its device returns 0 through
        :meth:`GPUToolConfig.ignores_device`).
        """
        from proto_tools.utils.device import parse_device_string

        spec = parse_device_string(self.device)
        return 0 if spec.kind == "cpu" else spec.count

    @property
    def cpus_per_instance(self) -> int | None:
        """Per-instance CPU consumption — drives ToolPool's CPU fan-out.

        Read by ToolPool only when ``gpus_per_instance == 0`` (CPU mode):

            - ``None`` is the default. ToolPool makes one direct call with all
              items and ignores ``pool.cpus``. Each extra subprocess consumes
              memory and takes time to start, so parallel workers help only
              when individual calls do enough work to offset that cost. Most
              CPU tools should keep this default, including quick operations,
              tools with internal threading such as MMseqs2 and MAFFT, and
              requests to rate-limited services such as NCBI, UniProt, and RCSB.
            - Positive int N: opt in to fan-out. ToolPool spawns
              ``max(1, pool.cpus // N)`` independent worker subprocesses,
              partitions items via LPT, and pins each worker's
              OMP/MKL/OPENBLAS/NUMEXPR thread budgets to N. Override only
              when (a) per-call work is heavy enough to amortize subprocess
              startup, (b) the tool is single-threaded (or N-threaded) per
              call, and (c) items are embarrassingly parallel.

        PyRosetta benefits from this option because initialization is expensive,
        scoring takes several seconds per pose, and poses are independent. Most
        other CPU tools should keep the default.

        When ``gpus_per_instance > 0`` this property is ignored.
        """
        return None

    @classmethod
    def minimal(cls, **kwargs: Any) -> "BaseConfig":
        """Create a config instance with minimal-cost defaults for smoke testing.

        Returns a valid config that exercises the tool's core logic as cheaply
        as possible — disabling expensive optional features (e.g. MSA generation),
        reducing iteration counts, and lowering sample counts.

        Subclasses override this to set tool-specific minimal defaults using
        ``setdefault`` so callers can still override any field explicitly::

            @classmethod
            def minimal(cls, **kwargs):
                kwargs.setdefault("use_msa", False)
                return super().minimal(**kwargs)

        This is used by parametrized test infrastructure (env-report, seed
        reproducibility) to run every registered tool without tool-specific
        hardcoding in test helpers.

        Args:
            **kwargs (Any): Field values passed to the config constructor. These
                take precedence over minimal defaults set by subclasses.

        Returns:
            BaseConfig: An instance of the config with minimal-cost defaults applied.
        """
        return cls(**kwargs)

    def effective_timeout(self) -> int | None:
        """Return the timeout the framework enforces. Override when the cap depends on other fields.

        Returns:
            int | None: Effective timeout in seconds, or None for no cap.
        """
        return self.timeout

    @field_validator("*", mode="before")
    @classmethod
    def _unset_blank_credential(cls, value: Any, info: ValidationInfo) -> Any:
        """Strip a credential, and fall back to its environment variable when blank as when omitted."""
        env_var = _extra_dict(cls.model_fields[info.field_name]).get("credential") if info.field_name else None
        if env_var is None or not (value is None or isinstance(value, str)):
            return value
        return (value or "").strip() or _credential_from_env(env_var)

    @field_validator("backend")
    @classmethod
    def _canonical_backend(cls, value: str | None) -> str | None:
        """Store an alias of a backend this tool implements as that backend's name."""
        if value is None:
            return None
        canonical = canonical_backend(value)
        return canonical if canonical in cls.supported_backend_devices else value

    @model_validator(mode="after")
    def _validate_backend(self) -> "BaseConfig":
        """Reject an explicit backend this tool does not implement or this config cannot use.

        An explicit backend also gives each unset :class:`PerBackend` field its default there.
        """
        if self.backend is None:
            return self
        if (refusal := self._setting_refusal(self.backend, self.device)) is not None:
            raise refusal
        self.__dict__.update(self._backend_default_values(self.backend))
        return self

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        """Reject malformed device strings at construction rather than at dispatch.

        Parsing is purely syntactic, so this stays independent of the hardware
        actually present: ``"cuda:7"`` validates on a machine with no GPU. Whether
        a remote device can run *this* tool is a separate question, answered at
        dispatch where the tool key is known.

        Args:
            value (str): Device string being validated.

        Returns:
            str: The device string without surrounding whitespace, so checks such as
                ``is_remote_device`` see the same string the parser did.

        Raises:
            ValueError: If the string is not a recognized device form.
        """
        from proto_tools.utils.device import parse_device_string

        parse_device_string(value)
        return value.strip()

    def preprocess(self, inputs: BaseToolInput) -> "BaseToolInput | tuple[BaseToolInput, BaseConfig]":
        """Transform inputs before tool execution. Override in subclasses.

        Return the prepared inputs alone, or — when preprocess also resolves a config setting
        that execution must see — ``(inputs, config)``. Never assign to ``self``: return an
        updated copy instead, so preprocess is idempotent and safe to run per chunk when a
        batch is fanned across workers.

        Args:
            inputs (BaseToolInput): Tool inputs to prepare.

        Returns:
            BaseToolInput | tuple[BaseToolInput, BaseConfig]: Prepared inputs, optionally
                paired with the config to execute with.
        """
        return inputs

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign a field, refusing writes to a config frozen for the duration of ``preprocess``.

        A ``Path`` assigned to a field that takes a path as a ``str`` is stored as a ``str``.
        """
        if name in type(self).model_fields and id(self) in _preprocess_frozen.get():
            raise TypeError(
                f"{type(self).__name__}.preprocess assigned to self.{name}. preprocess must not "
                f"mutate its config — the caller's config would carry the change into later "
                f"calls. Return an updated copy alongside the inputs instead:\n"
                f"    return inputs, self.model_copy(update={{{name!r}: ...}})"
            )
        super().__setattr__(name, coerce_path_field(type(self), name, value))

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 — overrides use it
        """Reason this config can't run on ``device``, or ``None`` if it can.

        Override in a tool's config to fail fast at dispatch when a setting needs a local
        resource (e.g. a local database or file) that can't be staged to a remote worker.
        The returned message is surfaced to the caller; ``None`` (the default) means compatible.

        Takes the device so an override can tell remote targets apart should more than one
        exist; today the only one is ``"modal"``.

        Args:
            device (RemoteDevice): Remote target, ``"modal"``.

        Returns:
            str | None: User-facing reason, or ``None`` when the config is compatible.
        """
        return None

    def local_execution_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 — overrides use it
        """Reason this call runs here rather than on ``device``, or ``None`` to dispatch normally.

        The soft counterpart to :meth:`remote_unsupported_reason`. That one refuses a call that
        cannot work remotely; this one redirects a call that would work but gains nothing, such as
        a search mode whose whole implementation is an HTTP request to a third-party service. The
        dispatcher rewrites ``device`` to ``"cpu"`` and logs the reason instead of raising.

        Args:
            device (RemoteDevice): Remote target, ``"modal"``.

        Returns:
            str | None: Reason to log, or ``None`` to dispatch to ``device``.
        """
        return None


class GPUToolConfig(BaseConfig):
    """Config of a tool that uses a GPU.

    Every ``@tool(uses_gpu=True)`` config inherits this. Its reference backend runs on cpu and cuda
    (``supported_backend_devices``), and it defaults ``device`` to ``"gpu"``, which each call
    resolves to an accelerator here that a backend runs on. At construction it refuses an explicit
    device of a kind no backend of the tool runs on, without probing the machine, so a config
    builds anywhere. The machine that runs the call checks its accelerators: an explicitly set
    device that none can take fails there, and a call left on the default falls back to cpu.
    :meth:`cpu_warning` decides how loudly a cpu run is reported, and :meth:`ignores_device`
    marks a mode that never touches the device.

    Attributes:
        device (str): Device to run the tool on. Defaults to ``"gpu"``.
    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}}

    device: str = ConfigField(
        title="Device",
        default="gpu",
        description="Device to run the tool on (e.g., 'gpu', 'gpu:0', 'gpux2', 'cuda', 'mps', 'cpu', 'modal')",
        include_in_key=False,
    )

    def cpu_warning(self) -> str | None:
        """Return the warning logged when a call with this config runs on cpu, or None for none.

        A GPU tool runs on cpu when ``device="cpu"`` is asked for, or when the default device finds
        no accelerator it can use, but most are slow there. None also makes that fallback an info
        log, not a warning. Override for a model that runs well on cpu (return None), or to name a
        better option, such as a smaller checkpoint, from this config's settings.

        Returns:
            str | None: The advice, or None when cpu is a reasonable place to run.
        """
        return "a GPU is recommended; use device='gpu' or 'modal'"

    def ignores_device(self) -> bool:
        """Return whether this config's call never uses its device, such as a search sent to a web API.

        When True, construction skips the device check, a local call resolves for cpu, the call
        claims no GPU (``gpus_per_instance == 0``), and the registry skips ``gpu_only``, the cpu
        notices and the ``device_count`` check. A remote device is still honoured.

        Returns:
            bool: False by default.
        """
        return False

    def resolve_execution(self, device: str, *, cpu_fallback: bool, inputs: BaseToolInput | None = None) -> Execution:
        """Resolve as :meth:`BaseConfig.resolve_execution`, for cpu when :meth:`ignores_device` holds locally."""
        if self.ignores_device() and not is_remote_device(device):
            device = "cpu"
        return super().resolve_execution(device, cpu_fallback=cpu_fallback, inputs=inputs)

    @property
    def gpus_per_instance(self) -> int:
        """Number of GPUs each worker needs: none when :meth:`ignores_device` holds, else from ``device``."""
        return 0 if self.ignores_device() else super().gpus_per_instance

    @model_validator(mode="after")
    def _validate_device_kind(self) -> "GPUToolConfig":
        """Run :meth:`check_device_kind` at construction."""
        self.check_device_kind()
        return self

    def check_device_kind(self) -> None:
        """Refuse a device no backend can use. This never probes the machine's accelerators.

        Skipped for a remote device and when :meth:`ignores_device` holds.

        Raises:
            BackendUnavailableError: When no candidate backend runs on the device's kind.
        """
        if is_remote_device(self.device) or self.ignores_device():
            return
        table = self.supported_backend_devices
        if self.backend is not None:
            if self.backend in table and (refusal := self._device_refusal(self.backend, self.device)):
                raise refusal
            return
        refusals: dict[str, BackendUnavailableError] = {
            name: refusal for name in table if (refusal := self._device_refusal(name, self.device))
        }
        if len(refusals) == len(table):
            raise (
                next(iter(refusals.values()))
                if len(refusals) == 1
                else NoCompatibleBackendError(type(self).tool_key, refusals)
            )


def _cache_exclude_map(model: BaseModel, _visited: set[int] | None = None) -> dict[str, Any]:
    """Build a ``model_dump(exclude=...)`` mapping that drops non-key fields at every level.

    ``cache_exclude_fields()`` names the fields of one config that do not affect its result.
    Applied only to the outer config, a nested config's ``verbose``, ``device``, and ``timeout``
    would still reach the cache key and split it. This walks the model tree and produces the
    nested exclude mapping Pydantic expects, including ``__all__`` entries for configs held in
    lists or dicts.
    """
    _visited = set() if _visited is None else _visited
    if id(model) in _visited:
        return {}
    _visited.add(id(model))

    exclude: dict[str, Any] = {}
    skip = model.cache_exclude_fields() if isinstance(model, BaseConfig) else set()
    for name in type(model).model_fields:
        if name in skip:
            exclude[name] = True
            continue
        value = getattr(model, name, None)
        if isinstance(value, BaseModel):
            if child := _cache_exclude_map(value, _visited):
                exclude[name] = child
        elif isinstance(value, list | tuple | set | frozenset | dict):
            members = value.values() if isinstance(value, dict) else value
            merged: dict[str, Any] = {}
            for member in members:
                if isinstance(member, BaseModel):
                    merged.update(_cache_exclude_map(member, _visited))
            if merged:
                exclude[name] = {"__all__": merged}
    return exclude


def _reachable_configs(config: BaseConfig) -> list[BaseConfig]:
    """Return ``config`` and every :class:`BaseConfig` reachable from it.

    Descends through nested models and through list, tuple, set, and dict fields, so a config
    held in a collection is found alongside one held directly. Every expanded object is
    recorded, so a shared or self-referencing model graph is walked once and terminates.
    """
    found: list[BaseConfig] = []
    visited: set[int] = set()
    pending: list[Any] = [config]
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        if isinstance(current, BaseModel):
            visited.add(id(current))
            if isinstance(current, BaseConfig):
                found.append(current)
            pending.extend(getattr(current, name, None) for name in type(current).model_fields)
        elif isinstance(current, list | tuple | set | frozenset):
            visited.add(id(current))
            pending.extend(current)
        elif isinstance(current, dict):
            visited.add(id(current))
            pending.extend(current.values())
    return found


def _nested_configs(config: BaseConfig) -> set[int]:
    """Collect ``id()`` of ``config`` and every :class:`BaseConfig` reachable from it."""
    return {id(nested) for nested in _reachable_configs(config)}


def _for_hosted_env(config: BaseConfig) -> BaseConfig:
    """Return the config a hosted process can honour: an MSA search runs against the remote API.

    A local search reads a provisioned database (``uniref30-2302`` is hundreds of gigabytes), which
    a hosted process cannot stage on demand, so the remote API is the only search it can run. Every
    config that searches MSAs nests the search as ``msa_search_config``, so one rule covers them
    all. A different database gives a different MSA depth and therefore a different result, so the
    substitution is logged rather than silent.

    Args:
        config (BaseConfig): The caller's config. It is never modified.

    Returns:
        BaseConfig: ``config`` itself, or a copy whose MSA search is remote.
    """
    search = getattr(config, "msa_search_config", None)
    if search is None or search.search_mode == "remote":
        return config
    logger.warning(
        "%s: searching MSAs remotely instead of against %r. A hosted environment cannot stage "
        "a local database, so results will differ from a local search.",
        type(config).__name__,
        search.dataset,
    )
    return config.model_copy(update={"msa_search_config": search.model_copy(update={"search_mode": "remote"})})


def _marked_preprocessed(config: BaseConfig) -> BaseConfig:
    """Return a copy of ``config`` recording that preprocess has run.

    A copy rather than the object itself, since ``preprocess`` may return the caller's config
    unchanged. Recording it in place would make the caller's own object claim the work was
    already done, and a second call reusing that object would skip preprocess entirely.

    Args:
        config (BaseConfig): Config to mark.

    Returns:
        BaseConfig: A copy carrying the completed state.
    """
    prepared = config.model_copy()
    prepared._preprocess_completed = True
    return prepared


def _has_input_refusal(refusal: BackendUnavailableError) -> bool:
    """Whether ``refusal`` is, or includes, an :class:`IncompatibleInputError`."""
    if isinstance(refusal, IncompatibleInputError):
        return True
    if isinstance(refusal, NoCompatibleBackendError):
        return any(isinstance(err, IncompatibleInputError) for err in refusal.errors.values())
    return False


def refuse_invalid_inputs(config: BaseConfig, inputs: BaseToolInput) -> None:
    """Raise when ``(inputs, config)`` fails universal call-level validation.

    Called once at each entry point before backend resolution, remote dispatch, or ``preprocess``.
    Skipped inside :func:`~proto_tools.utils.entry_checks.entry_checks_skipped`.

    Args:
        config (BaseConfig): The call's config.
        inputs (BaseToolInput): The call's inputs, the whole batch.

    Raises:
        ValueError: If :meth:`BaseConfig.invalid_input_reason` names a reason.
    """
    if entry_checks_are_skipped():
        return
    if (reason := config.invalid_input_reason(inputs)) is not None:
        tool = type(config).tool_key
        raise ValueError(f"{tool}: {reason}" if tool else reason)


def refuse_incompatible_inputs(config: BaseConfig, inputs: BaseToolInput, backend: str, device: str) -> None:
    """Raise when ``config`` cannot run ``inputs`` on ``backend`` and ``device``.

    What :meth:`BaseConfig.resolve_execution` asks of each candidate, for an entry point that does
    not resolve one: a dispatch to a remote device runs the backend it is sent, so the question has
    a single answer and asking it here keeps the refusal on this side of the dispatch. Resolution
    passes a candidate over; this refuses outright, since no other candidate is in play.

    Args:
        config (BaseConfig): The call's config.
        inputs (BaseToolInput): The call's inputs, the whole batch.
        backend (str): The backend the call would run on.
        device (str): The device it would run on there, not the logical device the caller named.

    Raises:
        IncompatibleInputError: If :meth:`BaseConfig.incompatible_input_reason` names a reason.
    """
    if (refusal := config._input_refusal(inputs, backend, device)) is not None:
        raise refusal


def run_preprocess(config: BaseConfig, inputs: BaseToolInput) -> tuple[BaseToolInput, BaseConfig]:
    """Run ``config.preprocess`` with the config frozen, returning prepared inputs and config.

    ``preprocess`` may return prepared inputs alone or an ``(inputs, config)``
    pair when it also resolves settings needed for execution. Normalize both
    forms to a pair for the caller.

    Freeze the config and its nested configs during preprocessing. Assigning to
    one then raises at the assignment instead of changing the caller's settings
    for later calls.

    Args:
        config (BaseConfig): Config whose ``preprocess`` to run.
        inputs (BaseToolInput): Tool inputs to prepare.

    The returned config records that preprocess ran, so a remote worker handed these prepared
    inputs does not repeat the work. See :meth:`BaseConfig.to_transport_dict`.

    Returns:
        tuple[BaseToolInput, BaseConfig]: Prepared inputs and the config to execute with.

    Raises:
        TypeError: If ``preprocess`` returns neither inputs nor an ``(inputs, config)`` pair.
    """
    # Adjusted before freezing, so preprocess sees the config this environment can actually honour.
    # Only where preprocess runs: a caller who prepared the work on their own machine keeps every
    # setting they chose, since the corpus was available where it was actually needed.
    if is_hosted_env():
        config = _for_hosted_env(config)

    token = _preprocess_frozen.set(_preprocess_frozen.get() | _nested_configs(config))
    try:
        result = config.preprocess(inputs)
    finally:
        _preprocess_frozen.reset(token)

    # A BaseToolInput is never a tuple, so the shape is unambiguous.
    if not isinstance(result, tuple):
        return result, _marked_preprocessed(config)
    if len(result) != 2:
        raise TypeError(
            f"{type(config).__name__}.preprocess returned a {len(result)}-tuple; return either "
            f"inputs, or (inputs, config)."
        )
    prepared, prepared_config = result
    if not isinstance(prepared_config, BaseConfig):
        raise TypeError(
            f"{type(config).__name__}.preprocess returned ({type(prepared).__name__}, "
            f"{type(prepared_config).__name__}); the second element must be a BaseConfig."
        )
    return prepared, _marked_preprocessed(prepared_config)
