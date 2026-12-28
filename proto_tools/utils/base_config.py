"""Shared configuration models and field metadata for tools."""

import getpass
import json
import logging
import os
import random
import socket
from collections.abc import Iterable
from contextvars import ContextVar
from functools import partial
from typing import Any, ClassVar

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
    REFERENCE,
    BackendHardwareError,
    BackendUnavailableError,
    IncompatibleCombination,
    IncompatibleConfigSettingError,
    IncompatibleDeviceError,
    NoCompatibleBackendError,
    get_backend,
    platform_key,
)
from proto_tools.utils.device import GPU_KINDS, RemoteDevice, is_remote_device, parse_device_string, resolve_device
from proto_tools.utils.file_inputs import coerce_path_field, coerce_path_values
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


def ConfigField(
    default: Any = ...,
    *,
    title: str | None = None,
    description: str | None = None,
    reload_on_change: bool = False,
    include_in_key: bool = True,
    credential: str | None = None,
    backend_incompatible_values: dict[str, tuple[Any, ...]] | None = None,
    **kwargs: Any,
) -> Any:
    """Define a config field and add its framework metadata to ``json_schema_extra``.

    Args:
        default (Any): Default value. Use ``...`` for required fields.
        title (str | None): Short user-readable title; must be a non-empty string.
        description (str | None): Field description; must be a non-empty string.
        reload_on_change (bool): If True, changing this field between persistent
            worker calls triggers a subprocess restart.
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
            (``"localfold"``), or a backend and device kind (``"localfold:mps"``) for a value only
            that build lacks. Any listed value makes that backend incompatible with the config (see
            :meth:`BaseConfig.incompatible_backend_reason`).
        kwargs: All other standard Pydantic Field arguments.

    Usage:
        param: int = ConfigField(default=42, title="Param", description="...")
    """
    _require_title_and_description("ConfigField", title, description)
    _reject_removed_ui_kwargs("ConfigField", kwargs)
    json_schema_extra = kwargs.get("json_schema_extra", {})

    json_schema_extra["reload_on_change"] = reload_on_change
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
        backend (str | None): The backend to run on, one of ``available_backends``. ``None`` resolves per
            call (see :meth:`resolve_execution`). Part of the cache key, so results from different
            backends never share an entry. See ``notes/backends.md``.
        available_backends (ClassVar[tuple[str, ...]]): The backends this tool implements, ``reference``
            first.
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

    available_backends: ClassVar[tuple[str, ...]] = (REFERENCE,)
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
    def reload_fields(cls) -> set[str] | None:
        """Return field names marked with ``reload_on_change=True``.

        A subclass may instead return worker-payload keys derived from its fields, or ``None`` when its
        calls run on a persistent worker in any reload state, so they neither restart the worker nor
        change the tracked values.
        """
        return {name for name, info in cls.model_fields.items() if _extra_dict(info).get("reload_on_change", False)}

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
        sits on this config or on one nested inside it.
        """
        model_dict = self.model_dump(exclude_none=True, exclude=_cache_exclude_map(self))
        return json.dumps(model_dict, sort_keys=True, default=str)

    device: str = ConfigField(
        title="Device",
        default="cpu",
        description="Device to run the tool on (e.g., 'cpu', 'gpu', 'gpu:0', 'cuda', 'modal')",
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
        """List ``available_backends`` as the choices of ``backend``, so schema readers see what the tool takes."""
        json_schema = handler.resolve_ref_schema(handler(core_schema))
        for option in json_schema.get("properties", {}).get("backend", {}).get("anyOf", []):
            if option.get("type") == "string":
                option["enum"] = list(cls.available_backends)
        if cls.backend_incompatible_combinations:
            json_schema["backend_incompatible_combinations"] = [
                {"backend": c.backend, "values": {name: list(options) for name, options in c.values.items()}}
                for c in cls.backend_incompatible_combinations
            ]
        return json_schema

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Reject a combination naming a field this config does not have, which could never match."""
        super().__pydantic_init_subclass__(**kwargs)
        for combination in cls.backend_incompatible_combinations:
            if unknown := sorted(set(combination.values) - set(cls.model_fields)):
                raise TypeError(
                    f"{cls.__name__}: IncompatibleCombination({combination.backend!r}) names no field {unknown}"
                )

    def backend_supported_devices(self, backend: str) -> frozenset[str]:
        """Return the device kinds this tool runs on with ``backend``.

        Defaults to everything the backend runs on. Override to narrow it where this tool's
        implementation on a backend runs on fewer kinds of device.

        Args:
            backend (str): A name from ``available_backends``.

        Returns:
            frozenset[str]: Device kinds, e.g. ``{"cpu", "cuda"}``.
        """
        return get_backend(backend).supported_devices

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
            backend (str): A name from ``available_backends``.
            device (str): The call's device; its kind selects build-specific keys.

        Returns:
            str | None: The reason, naming the settings at fault and the backend, or None.
        """
        if (conflict := self._settings_conflict(backend, device)) is None:
            return None
        settings, build = conflict
        return _conflict_reason(settings, backend, build)

    def _setting_refusal(self, backend: str, device: str) -> BackendUnavailableError | None:
        """Return why this config's settings cannot use ``backend`` on ``device``, or None."""
        tool = type(self).tool_key
        if backend not in self.available_backends:
            return BackendUnavailableError(
                tool,
                backend,
                f"backend {backend!r} is not implemented by this tool, which implements {list(self.available_backends)}",
            )
        if (reason := self.incompatible_backend_reason(backend, device)) is not None:
            conflict = self._settings_conflict(backend, device)
            # An override's own reason may span settings no marker lists, so only a listed refusal carries them.
            settings = None
            if conflict is not None and reason == _conflict_reason(conflict[0], backend, conflict[1]):
                settings = conflict[0]
            return IncompatibleConfigSettingError(tool, backend, reason, settings=settings)
        return None

    def _backend_refusal(self, backend: str, device: str) -> BackendUnavailableError | None:
        """Return why a call with this config cannot run on ``backend`` and ``device``, or None."""
        if (refusal := self._setting_refusal(backend, device) or self._device_refusal(backend, device)) is not None:
            return refusal
        if (reason := get_backend(backend).hardware_reason(device)) is not None:
            return BackendHardwareError(
                type(self).tool_key, backend, f"backend {backend!r} cannot run on this machine: {reason}"
            )
        return None

    def _device_refusal(self, backend: str, device: str) -> IncompatibleDeviceError | None:
        """Return why ``backend`` does not run on ``device``'s kind for this tool, or None."""
        kinds = self.backend_supported_devices(backend)
        kind = parse_device_string(device).kind
        # "gpu" is a request for any GPU kind, so a backend on at least one satisfies it
        if kind in kinds or (kind == "gpu" and kinds & set(GPU_KINDS)):
            return None
        wanted = "a GPU" if kind == "gpu" else kind
        reason = f"backend {backend!r} runs on {', '.join(sorted(kinds))}, not {wanted}"
        return IncompatibleDeviceError(type(self).tool_key, backend, reason, device=device)

    def resolve_execution(self, device: str) -> tuple[str, str]:
        """Return the backend and device a call with this config runs on.

        A remote device runs ``reference``, and refuses any other explicit ``backend``. An explicit
        ``backend`` is the only candidate. Otherwise
        the candidates are ``PROTO_BACKEND``, then the backends preferred on this platform, then
        ``reference``. The first candidate this config supports, that runs on the device's kind and
        whose hardware check passes, wins.

        A local ``gpu`` request is resolved first to this machine's GPUs (see
        :func:`~proto_tools.utils.device.resolve_device`), so the backend checks and build-specific
        markers see the concrete kind. ``gpu`` never resolves to ``cpu``; with no GPU visible it raises.

        Args:
            device (str): The call's device, e.g. ``"gpu"``, ``"cuda:0"`` or ``"modal"``.

        Returns:
            tuple[str, str]: The backend and the device to run on.

        Raises:
            ValueError: If ``PROTO_BACKEND`` names no registered backend, or ``gpu:N`` names a GPU
                past the visible count.
            RuntimeError: If a ``gpu`` form is requested and no GPU is visible.
            BackendUnavailableError: If the explicit backend cannot run the call (a subclass names
                why), or :class:`NoCompatibleBackendError` if no candidate can.
        """
        if is_remote_device(device):
            if self.backend is not None and self.backend != REFERENCE:
                raise BackendUnavailableError(
                    type(self).tool_key,
                    self.backend,
                    f"backend {self.backend!r} has no remote deployment; run locally or use 'reference'",
                )
            return REFERENCE, device
        if self.backend is not None:
            candidates = [self.backend]
        else:
            candidates = []
            if requested := os.environ.get(BACKEND_ENV_VAR):
                get_backend(requested)
                candidates.append(requested)
            here = platform_key()
            candidates += [name for name in self.available_backends if here in get_backend(name).preferred_on]
            candidates.append(REFERENCE)
        target = resolve_device(device)
        refusals: dict[str, BackendUnavailableError] = {}
        for name in dict.fromkeys(candidates):
            if (refusal := self._backend_refusal(name, target)) is None:
                return name, target
            if self.backend is not None:
                raise refusal
            logger.debug("Not resolving to backend %r: %s", name, refusal.reason)
            refusals[name] = refusal
        raise NoCompatibleBackendError(type(self).tool_key, refusals)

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
            - ``"gpu"`` / ``"cuda"`` / ``"gpu:N"`` → 1
            - ``"gpuxN"`` / ``"cudaxN"`` / ``"gpu:0,1"`` → N
            - ``"modal"`` → 1 (remote dispatch happens before pool partitioning)

        Override in subclasses when GPU need is decoupled from the device
        string — e.g. a model whose large checkpoint needs 4 GPUs regardless
        of input device, or a tool that toggles real GPU use via a separate
        config flag (see ``Mmseqs2HomologySearchConfig.gpus_per_instance``).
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

    @model_validator(mode="after")
    def _validate_backend(self) -> "BaseConfig":
        """Reject an explicit backend this tool does not implement or this config cannot use."""
        if self.backend is not None and (refusal := self._setting_refusal(self.backend, self.device)) is not None:
            raise refusal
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

    Every ``@tool(uses_gpu=True)`` config inherits this. It defaults ``device`` to ``"gpu"``, which
    each call resolves to this machine's GPU; ``gpu`` itself never resolves to ``cpu``. At
    construction it refuses an explicit device of a kind no backend of the tool runs on (see
    :meth:`BaseConfig.backend_supported_devices`), without probing the GPUs, so a config builds on
    any machine. The machine that runs the call checks its GPUs: an explicitly set ``gpu`` form
    with no GPU visible fails there, and a call left on the default falls back to cpu.
    :meth:`cpu_warning` decides how loudly a cpu run is reported.

    Attributes:
        device (str): Device to run the tool on. Defaults to ``"gpu"``.
    """

    device: str = ConfigField(
        title="Device",
        default="gpu",
        description="Device to run the tool on (e.g., 'gpu', 'gpu:0', 'gpux2', 'cuda', 'cpu', 'modal')",
        include_in_key=False,
    )

    def cpu_warning(self) -> str | None:
        """Return the warning logged when a call with this config runs on cpu, or None for none.

        A GPU tool runs on cpu when ``device="cpu"`` is asked for, or when the default device finds
        no GPU, but most are slow there. None also makes that fallback an info log, not a warning.
        Override for a model that runs well on cpu (return None), or to name a better option, such
        as a smaller checkpoint, from this config's settings.

        Returns:
            str | None: The advice, or None when cpu is a reasonable place to run.
        """
        return "a GPU is recommended; use device='gpu' or 'modal'"

    @model_validator(mode="after")
    def _validate_device_kind(self) -> "GPUToolConfig":
        """Run :meth:`check_device_kind` at construction."""
        self.check_device_kind()
        return self

    def check_device_kind(self) -> None:
        """Refuse a device no backend can use. This never probes the machine's GPUs.

        Override to skip the check where this config ignores the device.

        Raises:
            BackendUnavailableError: When no candidate backend runs on the device's kind.
        """
        if is_remote_device(self.device):
            return
        if self.backend is not None:
            if self.backend in self.available_backends and (refusal := self._device_refusal(self.backend, self.device)):
                raise refusal
        else:
            refusals: dict[str, BackendUnavailableError] = {
                name: refusal
                for name in self.available_backends
                if (refusal := self._device_refusal(name, self.device))
            }
            if len(refusals) == len(self.available_backends):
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
