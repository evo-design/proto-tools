"""Shared input and output models, metric containers, and execution metadata."""

import copy
import json
import math
import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import ItemsView, Iterator, KeysView, Mapping, ValuesView
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

if TYPE_CHECKING:
    # Type-only: ModelWrapValidatorHandler was added in pydantic 2.5, but the runtime code
    # only uses it as an annotation. Importing it lazily keeps the actual floor at pydantic>=2.0.
    from pydantic import ModelWrapValidatorHandler

    # Type-only: BaseConfig lives in base_config, which this module must not import at runtime.
    from proto_tools.utils.base_config import BaseConfig

from proto_tools.utils.compressed_array import is_compressed_array
from proto_tools.utils.export_names import sanitize_field
from proto_tools.utils.file_inputs import coerce_path_field, coerce_path_values

_REMOVED_UI_KWARGS = frozenset({"advanced", "hidden", "depends_on"})


def _reject_removed_ui_kwargs(field_helper: str, kwargs: dict[str, Any]) -> None:
    """Reject field kwargs that are not supported."""
    removed = sorted(_REMOVED_UI_KWARGS.intersection(kwargs))
    if not removed:
        return
    names = ", ".join(removed)
    raise TypeError(f"{field_helper} does not accept the kwarg(s): {names}.")


def _broadcast_clone(value: Any) -> Any:
    """Return an independent copy of one broadcast element so slots don't alias."""
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return value.model_copy()
    return copy.deepcopy(value)


def _require_title_and_description(field_helper: str, title: str | None, description: str | None) -> None:
    """Ensure ``title=`` and ``description=`` are non-empty.

    Both are surfaced via ``model_json_schema()`` and must be non-empty strings.
    """
    missing = []
    if not title:
        missing.append("title=")
    if not description:
        missing.append("description=")
    if not missing:
        return
    names = " and ".join(missing)
    raise TypeError(f"{field_helper} requires {names} as non-empty kwarg(s).")


def InputField(
    default: Any = ...,
    *,
    title: str | None = None,
    description: str | None = None,
    include_in_key: bool = True,
    broadcastable: bool = False,
    **kwargs: Any,
) -> Any:
    """Custom Field wrapper for tool Input classes.

    Args:
        default (Any): Default value. Use ``...`` for required fields.
        title (str | None): Short user-readable title; must be a non-empty string.
        description (str | None): Field description; must be a non-empty string.
        include_in_key (bool): If False, field is excluded from tool cache key
            generation.
        broadcastable (bool): If True, this is a member of the tool's
            ``iterable_input_fields`` parallel group whose value is either supplied
            once (length 1, broadcast to all items) or once per item (length N,
            strict 1:1). ``BaseToolInput.broadcast_parallel_fields`` normalizes it to
            length N at construction, so the dedup/cache/partition machinery treats it
            as an ordinary aligned parallel field. The field must be a ``list | None``.
        kwargs: All other standard Pydantic Field arguments.
    """
    _require_title_and_description("InputField", title, description)
    _reject_removed_ui_kwargs("InputField", kwargs)
    json_schema_extra = kwargs.get("json_schema_extra", {})
    json_schema_extra["include_in_key"] = include_in_key
    json_schema_extra["_field_type"] = "InputField"
    if broadcastable:
        json_schema_extra["broadcastable"] = True
    kwargs["json_schema_extra"] = json_schema_extra
    return Field(default, title=title, description=description, **kwargs)


class ToolExecutionError(Exception):
    """Exception raised when a tool execution fails."""

    def __init__(self, message: str):
        """Initialize ToolExecutionError."""
        self.message = message
        super().__init__(message)


class MissingAssetError(ToolExecutionError):
    """Raised when a tool's required external asset isn't provisioned on disk.

    Signalled by a tool's setup script, which emits a
    ``[proto-tools] ASSET_NOT_AVAILABLE: <toolkit>:<asset_kind>`` sentinel and
    exits 64. ``ToolInstance`` recognises that sentinel and raises this
    exception in place of a generic ``RuntimeError`` so the test layer can
    convert it into a skip (rather than a hard failure) on machines that
    haven't been provisioned with gated weights, large databases, etc.

    Attributes:
        toolkit (str): Toolkit directory name (e.g. ``"alphafold3"``).
        asset_kind (str): Kind of missing asset (``"weights"``, ``"database"``,
            ``"dataset"``).
    """

    def __init__(self, toolkit: str, asset_kind: str, details: str = ""):
        """Initialize MissingAssetError."""
        self.toolkit = toolkit
        self.asset_kind = asset_kind
        self.message = f"{toolkit}: {asset_kind} not provisioned"
        if details:
            self.message = f"{self.message}\n{details}"
        # Skip ToolExecutionError.__init__
        Exception.__init__(self, self.message)


def _extra_dict(info: Any) -> dict[str, Any]:
    """Return ``json_schema_extra`` as a plain dict, defaulting to ``{}``."""
    extra = info.json_schema_extra
    return extra if isinstance(extra, dict) else {}


MetricValue = float | int | bool | list[float] | list[float | None] | list[list[float]]

# Optimization direction: whether higher, lower, or in-range values are "better".
Directionality = Literal["higher", "lower", "in-range", "context-dependent"]


class MetricSpec(TypedDict, total=False):
    """Declarative per-metric metadata describing range, type, and availability.

    All fields are optional (``total=False``). Subclasses of :class:`Metrics`
    declare a ``metric_spec: ClassVar[dict[str, MetricSpec]]`` mapping each
    metric name to one of these dicts.

    Attributes:
        description (str): Human-readable description of the metric.
        availability (str): When the metric is present in the output — e.g.
            ``"always"``, ``"multi-chain input only"``, ``"depends on model output"``.
        type (str): Expected value shape as a string — e.g. ``"float"``,
            ``"int"``, ``"bool"``, ``"list[float]"``, ``"list[float|None]"``,
            ``"list[list[float]]"``.
        min (float | None): Minimum valid value (element-wise for list types);
            ``None`` means unbounded below.
        max (float | None): Maximum valid value (element-wise for list types);
            ``None`` means unbounded above.
        unit (str | None): Unit string for the value, e.g. ``"REU"``, ``"Å"``, ``"bits"``.
        better_values_are (Directionality): Optimization direction — ``"higher"`` (larger is
            better, e.g. ``avg_plddt``, ``tm_score``), ``"lower"`` (smaller is better,
            e.g. ``perplexity``, ``rmsd``, energy in REU), ``"in-range"`` (best within
            a target band rather than monotonic), or ``"context-dependent"`` (no
            universal direction; depends on the task, e.g. raw counts, secondary-
            structure percentages).
    """

    description: str
    availability: str
    type: str
    min: float | None
    max: float | None
    unit: str | None
    better_values_are: Directionality


_METRICS_REGISTRY: dict[str, type["Metrics"]] = {}

# Declared on every Metrics subclass but never a metric, so metric iteration skips them.
_NON_METRIC_FIELDS = frozenset({"primary_metric", "metric_type"})

# Canonical unit vocabulary. A metric that is a dimensionless [0, 1] score takes ``None``,
# not a unit string: it is a score, not a quantity of anything.
CANONICAL_UNITS = frozenset(
    {"Å", "Å²", "REU", "REU/Å²", "kcal/mol", "nM", "log10(μM)", "%", "count", "residues", "bits"}
)


def MetricField(  # Capitalized to mirror InputField and ConfigField
    *,
    better_values_are: Directionality,
    availability: str = "always",
    min_value: float | None = None,
    max_value: float | None = None,
    unit: str | None = None,
    description: str | None = None,
    default: Any = None,
) -> Any:
    """Declare a typed metric field, tagging it so it is reported as a metric.

    Tagging is what separates a metric from a raw payload field. A ``Metrics``
    subclass may declare both: ``logits`` and ``vocab`` are payload and stay out
    of ``items()``, ``keys()`` and ``__contains__``, while a ``MetricField`` is
    walked by all of them once it holds a value.

    ``min_value`` and ``max_value`` are recorded in the spec rather than enforced
    as Pydantic ``ge``/``le``. Bounds are checked by :meth:`Metrics.validate_against_spec`,
    which tests call explicitly, so a tool is never refused at construction for a
    value a fraction outside a bound. They also apply element-wise to list and
    matrix metrics, where ``ge``/``le`` could not reach the elements at all.

    Args:
        better_values_are (Directionality): Optimization direction for this metric.
        availability (str): When the metric is populated. ``"always"`` means
            ``validate_against_spec`` requires it; anything else documents the condition.
        min_value (float | None): Lower bound, element-wise for list types; ``None`` is unbounded.
        max_value (float | None): Upper bound, element-wise for list types; ``None`` is unbounded.
        unit (str | None): A member of :data:`CANONICAL_UNITS`, or ``None`` for a
            dimensionless score.
        description (str | None): Human-readable description for docs and schemas.
        default (Any): Field default, ``None`` for a metric a run may not emit. Presence
            is enforced by ``availability``, which ``validate_against_spec`` reads, rather
            than by making the field required: a tool that omits a metric reports the
            metrics it has instead of failing to construct its output at all.

    Returns:
        Any: A ``pydantic.Field`` carrying the metric metadata under
            ``json_schema_extra["_metric_spec"]``.
    """
    spec: dict[str, Any] = {
        "availability": availability,
        "min": min_value,
        "max": max_value,
        "unit": unit,
        "better_values_are": better_values_are,
    }
    if description is not None:
        spec["description"] = description
    return Field(
        default=default,
        description=description,
        json_schema_extra={"_metric_spec": spec},
    )


def _spec_type_of(annotation: Any) -> str | None:
    """Derive a ``MetricSpec["type"]`` string from a field annotation, or None if unrecognized."""
    text = str(annotation)
    for prefix in ("typing.Optional[", "Optional["):
        if text.startswith(prefix):
            text = text[len(prefix) : -1]
    text = text.replace("typing.", "").replace("<class '", "").replace("'>", "")
    text = text.replace(" | None", "").replace("None | ", "").replace(" ", "")
    return {
        "float": "float",
        "int": "int",
        "bool": "bool",
        "list[float]": "list[float]",
        "list[float|None]": "list[float|None]",
        "list[Optional[float]]": "list[float|None]",
        "list[list[float]]": "list[list[float]]",
    }.get(text)


class Metrics(BaseModel):
    """Dual-access metric container for tool outputs.

    Stores arbitrary metric values via Pydantic's ``extra="allow"``, so values
    are accessible both as attributes (``m.plddt``) and as items (``m["plddt"]``).
    Subclasses may declare additional Pydantic fields for raw model outputs
    (logits, vocab, pdb_source, etc.) — those live in ``__dict__`` and do not
    leak into metric iteration. ``items``, ``keys``, ``values``, and
    ``__contains__`` walk ``__pydantic_extra__`` only.

    Subclasses declare ``metric_spec`` to document ranges, types, and
    availability. Validation against the spec is performed by test helpers
    (``tests/tool_infra_tests/_metric_helpers.py``, which walks an output with
    :func:`walk_metrics`), not at construction.

    Example:
        >>> class ESM2Score(Metrics):
        ...     metric_spec: ClassVar = {
        ...         "perplexity": {"type": "float", "min": 1.0, "max": None},
        ...         "log_likelihood": {"type": "float", "min": None, "max": 0.0},
        ...     }
        ...     logits: list[list[float]] | None = None  # raw model output
        >>> s = ESM2Score(perplexity=3.14, log_likelihood=-10.5, logits=[[0.1]])
        >>> s.perplexity
        3.14
        >>> s["perplexity"]
        3.14
        >>> s.logits
        [[0.1]]
        >>> list(s.items())
        [('perplexity', 3.14), ('log_likelihood', -10.5)]
        >>> "logits" in s
        False

    Attributes:
        metric_spec (ClassVar[dict[str, MetricSpec]]): Per-subclass declarative
            metadata describing each metric's type, range, and availability.
            Empty on the base class; subclasses override.
        primary_metric (str | None): Name of the metric that best summarizes
            the result overall (e.g. ``"avg_plddt"`` for AlphaFold2). Used by
            downstream UI and reporting to pick a headline value. A class whose
            headline depends on the run overrides :meth:`primary_metric_for`
            rather than fixing this default.
    """

    model_config = ConfigDict(extra="allow")

    metric_spec: ClassVar[dict[str, MetricSpec]] = {}
    # Declaration order, not a set, so items() and the docs report metrics in the order declared.
    _metric_field_names: ClassVar[tuple[str, ...]] = ()
    primary_metric: str | None = Field(
        default=None,
        title="Primary Metric",
        description="Headline metric used to rank results.",
    )
    metric_type: str = Field(
        default="Metrics",
        title="Metric Type",
        description="Concrete Metrics subclass tag; enables typed reconstruction after a serialization round-trip.",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Register each Metrics subclass by name so a serialized tag can rebuild the concrete type."""
        super().__init_subclass__(**kwargs)
        _METRICS_REGISTRY[cls.__name__] = cls

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Collect ``MetricField`` declarations into ``_metric_field_names`` and ``metric_spec``.

        Runs after Pydantic has built ``model_fields``, so annotations are resolved
        and a field's declared type can be read. Inherited fields are included, so a
        subclass of a subclass reports its parent's metrics too. Entries declared both
        as a ``MetricField`` and in a hand-written ``metric_spec`` dict are a
        contradiction waiting to drift apart, so they raise rather than pick a winner.
        """
        super().__pydantic_init_subclass__(**kwargs)
        names: list[str] = []
        derived: dict[str, MetricSpec] = {}
        for name, field in cls.model_fields.items():
            if name in _NON_METRIC_FIELDS:
                continue
            extra = field.json_schema_extra
            spec = extra.get("_metric_spec") if isinstance(extra, dict) else None
            if not isinstance(spec, dict):
                continue
            names.append(name)
            entry = dict(spec)
            spec_type = _spec_type_of(field.annotation)
            if spec_type is not None:
                entry["type"] = spec_type
            derived[name] = entry  # type: ignore[assignment]  # built to MetricSpec's shape
        cls._metric_field_names = tuple(names)
        own = dict(vars(cls).get("metric_spec", {}))
        clash = sorted(set(own) & set(derived))
        if clash:
            raise TypeError(
                f"{cls.__name__} declares {clash} both as a MetricField and in metric_spec. "
                "Keep one: the MetricField, unless the metric has no typed field."
            )
        if derived:
            merged: dict[str, MetricSpec] = {}
            for base in reversed(cls.__mro__[1:]):
                merged.update(getattr(base, "metric_spec", {}) or {})
            merged.update(own)
            merged.update(derived)
            cls.metric_spec = merged

    @model_validator(mode="wrap")
    @classmethod
    def _rebuild_subtype(cls, data: Any, handler: "ModelWrapValidatorHandler[Metrics]") -> "Metrics":
        """Rebuild the concrete subclass when validating a dict carrying its ``metric_type`` tag.

        A cloud round-trip dumps a subclass (e.g. ``ESMFold2Metrics``) to a plain dict with no
        class identity; validating that dict against the base-typed field (``Structure.metrics: Metrics``)
        would otherwise yield a base ``Metrics``. The tag lets us re-dispatch to the registered subclass.
        """
        if isinstance(data, dict):
            tag = data.get("metric_type")
            target = _METRICS_REGISTRY.get(tag) if isinstance(tag, str) else None
            if target is not None and target is not cls and issubclass(target, cls):
                return target.model_validate(data)
        return handler(data)

    @model_serializer(mode="wrap")
    def _omit_absent_metrics(self, handler: Any) -> dict[str, Any]:
        """Drop declared-but-unpopulated metrics so a dump matches ``dict(self.items())``.

        A monomer's ``iptm`` is declared and ``None``. Keeping it in the payload would
        tell every reader the tool emitted a null confidence rather than none at all,
        and would disagree with ``items()``. Dropping it keeps the two in step; the
        field's ``None`` default restores it on the way back in.
        """
        dumped = handler(self)
        if not isinstance(dumped, dict):
            return dumped  # type: ignore[no-any-return]  # a non-dict dump has no metrics to drop
        for name in type(self)._metric_field_names:
            if dumped.get(name, False) is None:
                del dumped[name]
        return dumped

    @model_validator(mode="after")
    def _stamp_metric_type(self) -> "Metrics":
        """Stamp the concrete class name so the tag survives a later ``model_dump`` round-trip."""
        if self.metric_type == "Metrics" and type(self).__name__ != "Metrics":
            object.__setattr__(self, "metric_type", type(self).__name__)
        return self

    def __init__(self, **data: Any) -> None:
        """Accept arbitrary metric keyword arguments alongside declared fields.

        ``extra="allow"`` permits any extra keyword — this explicit ``__init__``
        signature tells type-checkers (mypy/pyright) that unknown kwargs are
        fine when instantiating a ``Metrics`` subclass, which they otherwise
        flag as ``call-arg`` errors.
        """
        super().__init__(**data)

    @model_validator(mode="before")
    @classmethod
    def _exclude_none_values(cls, data: Any) -> Any:
        """Strip ``None``-valued *extras* so absent metrics are truly absent.

        Callers that pass ``Metrics(chain_plddt=None)`` (e.g. when a model
        didn't emit a per-chain metric) get ``"chain_plddt" in metrics == False``
        rather than a sentinel ``None`` showing up in iteration. Declared
        fields are left alone so explicit ``None`` goes through Pydantic's
        normal default/assignment logic — otherwise an explicit
        ``primary_metric=None`` on a subclass with a non-``None`` default
        would silently fall back to the default.
        """
        if isinstance(data, dict):
            declared = set(cls.model_fields)
            return {k: v for k, v in data.items() if v is not None or k in declared}
        return data

    # ── Mapping-style access (populated MetricFields, then extras) ───────────

    def _populated(self) -> dict[str, MetricValue]:
        """Metrics this run actually has: declared ``MetricField``s holding a value, then extras.

        A declared metric left unpopulated is absent here, so ``"iptm" in m`` is
        False for a monomer while ``m.iptm`` still returns ``None`` rather than
        raising. Payload fields are never included.
        """
        populated: dict[str, MetricValue] = {}
        for name in type(self)._metric_field_names:
            value = getattr(self, name, None)
            if value is not None:
                populated[name] = value
        populated.update(self.__pydantic_extra__ or {})
        return populated

    def __getitem__(self, key: str) -> MetricValue:
        """Return the metric value for ``key``.

        Args:
            key (str): The metric name.

        Returns:
            MetricValue: The stored metric value.

        Raises:
            KeyError: If no metric of that name is populated on this run.
        """
        populated = self._populated()
        if key not in populated:
            raise KeyError(key)
        return populated[key]

    def __setitem__(self, key: str, value: MetricValue) -> None:
        """Set a metric value by name, routing to the declared field when there is one.

        Args:
            key (str): The metric name.
            value (MetricValue): The metric value to store.
        """
        if key in type(self)._metric_field_names:
            setattr(self, key, value)
            return
        extra = self.__pydantic_extra__
        if extra is None:
            extra = {}
            object.__setattr__(self, "__pydantic_extra__", extra)
        extra[key] = value

    def __contains__(self, key: object) -> bool:
        """Whether a metric of that name is populated on this run."""
        return key in self._populated()

    def __iter__(self) -> Iterator[str]:  # type: ignore[override]
        """Iterate over populated metric names (not values)."""
        return iter(self._populated())

    def __len__(self) -> int:
        """Return the number of populated metrics."""
        return len(self._populated())

    def keys(self) -> KeysView[str]:
        """Return a view over populated metric names."""
        return self._populated().keys()

    def values(self) -> ValuesView[MetricValue]:
        """Return a view over populated metric values."""
        return self._populated().values()

    def items(self) -> ItemsView[str, MetricValue]:
        """Return a view over (name, value) pairs of populated metrics."""
        return self._populated().items()

    def get(self, key: str, default: Any = None) -> Any:
        """Return the metric value for ``key`` if populated, else ``default``."""
        return self._populated().get(key, default)

    def update(self, other: "Metrics | Mapping[str, MetricValue]") -> None:
        """Merge metrics from ``other`` into this container in place.

        Args:
            other (Metrics | Mapping[str, MetricValue]): Metrics to merge.
                Existing keys are overwritten.
        """
        src = other._populated() if isinstance(other, Metrics) else other
        for key, value in src.items():
            self[key] = value

    @classmethod
    def primary_metric_for(cls, _inputs: "BaseToolInput", _config: "BaseConfig") -> str | None:
        """Return the headline metric for a run with these inputs and config.

        The base class has no opinion and returns ``None``; the class default for
        ``primary_metric`` stands. A subclass overrides this when the right headline
        depends on the run rather than being fixed — a scoring mode that emits a
        different metric, for instance. Returning ``None`` from an override is
        meaningful: it says this run has no headline metric at all.

        The tool wrapper calls this once per run and stamps the answer onto every
        metrics container in the output, so a tool function never passes its config
        to a ``Metrics`` constructor. Only classes that override it are consulted.

        Args:
            _inputs (BaseToolInput): The run's inputs. Unused here.
            _config (BaseConfig): The run's config. Unused here.

        Returns:
            str | None: The metric name to use as the headline, or ``None``.
        """
        return None

    @property
    def primary_value(self) -> MetricValue | None:
        """Value of the metric named by ``primary_metric``, or ``None`` if unset.

        Convenience shortcut for ``self[self.primary_metric]`` with a fallback
        when either ``primary_metric`` is not declared or the named metric is
        not present in the container.
        """
        if self.primary_metric and self.primary_metric in self:
            return self[self.primary_metric]
        return None

    def validate_against_spec(self) -> None:
        """Assert spec-declared metrics are present, correctly typed, and in-range.

        Four checks, in order:

        0. **Headline**: a class that picks its headline per run (see
           :func:`chooses_primary_metric`) must name a metric this run emitted.
           Classes with a fixed default are exempt, so adding the hook to one
           toolkit cannot start failing another.
        1. **Presence**: every ``metric_spec`` entry whose ``availability`` is
           ``"always"`` must be a stored key on this container. Absent
           always-available metrics are a tool bug, not a quiet miss.
        2. **Type**: when the spec declares a ``type`` string (e.g. ``"float"``,
           ``"list[float|None]"``), the runtime value must match. Type
           mismatches raise immediately — they indicate a tool bug (e.g.
           emitting a numpy scalar instead of a native Python type).
        3. **Range**: each stored value whose name appears in ``metric_spec``
           is checked element-wise against the spec's ``min``/``max`` bounds.
           Keys not declared in the spec are skipped (permissive: tools may
           emit undeclared metrics). ``None`` entries in list-valued metrics
           (per-position gaps) are also skipped.

        This is **not** called at construction time by design: tools stay
        fast and emit whatever they emit. Validation is invoked explicitly
        from tests (see ``tests/tool_infra_tests/_metric_helpers.py``).

        Raises:
            AssertionError: With a precise message naming the offending metric
                and bound (or the missing always-available metric).
        """
        for name, spec in self.metric_spec.items():
            if spec.get("availability") == "always" and name not in self:
                raise AssertionError(
                    f"Metric {name!r} declared as always-available but missing from {type(self).__name__}"
                )
        if chooses_primary_metric(type(self)) and self.primary_metric is not None and self.primary_metric not in self:
            raise AssertionError(
                f"{type(self).__name__}.primary_metric is {self.primary_metric!r}, which this run did not emit; "
                f"metrics present: {sorted(self.keys())}"
            )
        for name, value in self.items():
            value_spec = self.metric_spec.get(name)
            if value_spec is None:
                continue
            type_str = value_spec.get("type")
            if type_str is not None:
                # Spec-driven dispatch: type check + bounds in one pass
                if type_str == "bool":
                    if not isinstance(value, bool):
                        raise AssertionError(
                            f"Metric {name!r} has type {type(value).__name__} but spec declares 'bool'"
                        )
                elif type_str in ("float", "int"):
                    _check_scalar_in_spec(name, value, value_spec)
                elif type_str.startswith("list"):
                    _check_list_in_spec(name, value, value_spec)
                else:
                    raise AssertionError(f"Metric {name!r} has unrecognized spec type {type_str!r}")
            else:
                # Legacy fallback: runtime type dispatch (no type checking, bounds only)
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    _check_scalar_in_spec(name, value, value_spec)
                elif isinstance(value, list):
                    _check_list_in_spec(name, value, value_spec)


def _check_scalar_in_spec(name: str, value: Any, spec: MetricSpec) -> None:
    """Validate a scalar metric's type and bounds against its spec."""
    type_str = spec.get("type")
    if type_str == "float" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
        raise AssertionError(f"Metric {name!r} has type {type(value).__name__} but spec declares 'float'")
    if type_str == "int" and (not isinstance(value, int) or isinstance(value, bool)):
        raise AssertionError(f"Metric {name!r} has type {type(value).__name__} but spec declares 'int'")
    if not isinstance(value, (int, float)):
        return  # non-numeric reached via legacy path; nothing to bound-check
    if isinstance(value, float) and not math.isfinite(value):
        raise AssertionError(f"Metric {name!r}={value} is not finite (NaN/Inf rejected by spec)")
    min_v = spec.get("min")
    max_v = spec.get("max")
    if min_v is not None and value < min_v:
        raise AssertionError(f"Metric {name!r}={value} below declared min {min_v}")
    if max_v is not None and value > max_v:
        raise AssertionError(f"Metric {name!r}={value} above declared max {max_v}")


def _check_list_in_spec(name: str, value: Any, spec: MetricSpec) -> None:
    """Validate a list metric's type and element-wise bounds against its spec.

    When the spec declares a ``type`` string, element types are enforced:

    - ``"list[float]"``: elements must be numeric (``int`` or ``float``).
    - ``"list[float|None]"``: elements may be numeric or ``None``.
    - ``"list[list[float]]"``: elements must be lists of numerics.

    When no ``type`` is declared, falls back to permissive bounds-only
    checking (skips non-numeric entries silently).

    ``None`` entries in ``list[float|None]`` metrics are skipped during
    bounds checking (per-position gaps where the metric is undefined).
    """
    type_str = spec.get("type")
    # Reject a value that is not a list at all
    if not isinstance(value, list):
        raise AssertionError(
            f"Metric {name!r} has type {type(value).__name__} but spec declares {type_str or 'list'!r}"
        )
    # Decide which element types to enforce; with no declared type, only bounds are checked
    strict = type_str is not None
    allow_none = type_str == "list[float|None]"
    expect_inner_list = type_str is not None and type_str.startswith("list[list")
    # Pre-compute the unwrapped inner spec for list[list[float]] to avoid per-element allocation
    inner_spec: MetricSpec | None = (
        {"type": "list[float]", "min": spec.get("min"), "max": spec.get("max")} if expect_inner_list else None
    )
    min_v = spec.get("min")
    max_v = spec.get("max")
    # Check each element's type, then its finiteness and bounds
    for i, entry in enumerate(value):
        # Skip None gaps, which a typed spec allows only for list[float|None]
        if entry is None:
            if strict and not allow_none:
                raise AssertionError(f"Metric {name!r} element at index {i} is None but spec declares {type_str!r}")
            continue
        # Recurse into nested lists with the inner list[float] spec (or this spec when untyped)
        if isinstance(entry, list):
            if strict and not expect_inner_list:
                raise AssertionError(f"Metric {name!r} element at index {i} is a list but spec declares {type_str!r}")
            _check_list_in_spec(f"{name}[{i}]", entry, inner_spec if inner_spec is not None else spec)
            continue
        # Treat bools as non-numeric even though bool subclasses int
        if isinstance(entry, bool):
            if strict:
                raise AssertionError(
                    f"Metric {name!r} element at index {i} has type bool but spec declares {type_str!r}"
                )
            continue
        # Reject other non-numeric entries when typed; skip them when untyped
        if not isinstance(entry, (int, float)):
            if strict:
                raise AssertionError(
                    f"Metric {name!r} element at index {i} has type {type(entry).__name__} "
                    f"but spec declares {type_str!r}"
                )
            continue
        # A bare number where list[list[float]] expects an inner list is an error
        if expect_inner_list:
            raise AssertionError(
                f"Metric {name!r} element at index {i} is {type(entry).__name__} but spec expects inner list"
            )
        # Reject NaN and Inf, then enforce the declared min and max
        if isinstance(entry, float) and not math.isfinite(entry):
            raise AssertionError(
                f"Metric {name!r} element at index {i} = {entry} is not finite (NaN/Inf rejected by spec)"
            )
        if min_v is not None and entry < min_v:
            raise AssertionError(f"Metric {name!r} element at index {i} = {entry} below declared min {min_v}")
        if max_v is not None and entry > max_v:
            raise AssertionError(f"Metric {name!r} element at index {i} = {entry} above declared max {max_v}")


def chooses_primary_metric(metrics_class: type[Metrics]) -> bool:
    """Return whether ``metrics_class`` picks its headline metric per run.

    True when the class, or one of its bases below :class:`Metrics`, declares its own
    :meth:`Metrics.primary_metric_for`. Identity on the bound classmethod cannot answer
    this: attribute access builds a fresh object each time, so even ``Metrics`` would
    compare unequal to itself. The declaration is looked up in the MRO instead.

    Args:
        metrics_class (type[Metrics]): The container class to inspect.

    Returns:
        bool: Whether the class overrides the hook.
    """
    for klass in metrics_class.__mro__:
        if klass is Metrics:
            return False
        if "primary_metric_for" in klass.__dict__:
            return True
    return False


def walk_metrics(obj: object) -> Iterator[Metrics]:
    """Yield every :class:`Metrics` instance reachable from ``obj``.

    Recurses through ``BaseModel`` fields and ``list``/``tuple`` containers, so it finds
    metrics on direct-store outputs (``output.metrics``), iterable outputs
    (``output.scores[i]``, where each item is itself a ``Metrics``), and
    structures-with-metrics (``output.structures[i].metrics``).

    Args:
        obj (object): Any object to search; typically a ``BaseToolOutput``.

    Yields:
        Metrics: Each metrics container found, in field-declaration order.
    """
    if isinstance(obj, Metrics):
        yield obj
        return
    if isinstance(obj, BaseModel):
        for field_name in type(obj).model_fields:
            try:
                value = getattr(obj, field_name)
            except AttributeError:
                continue
            yield from walk_metrics(value)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from walk_metrics(item)


class BaseToolInput(BaseModel):
    """Base class for primary tool inputs.

    All tools should extend this with tool-specific primary input fields.

    Parameters that are not primary inputs should use the
    proto_tools.utils.BaseConfig class.
    """

    model_config = ConfigDict(
        extra="forbid",  # Catch typos in config keys
        validate_assignment=True,  # Validate on field updates
        use_enum_values=True,  # Serialize enums as values
        validate_default=True,  # Validate default values
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_path_objects(cls, data: Any) -> Any:
        """Accept a ``Path`` wherever a field takes a path as a ``str``."""
        return coerce_path_values(cls, data)

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign a field, accepting a ``Path`` for a field that takes a path as a ``str``."""
        super().__setattr__(name, coerce_path_field(type(self), name, value))

    @classmethod
    def cache_exclude_fields(cls) -> set[str]:
        """Return field names marked with ``include_in_key=False``."""
        return {name for name, info in cls.model_fields.items() if not _extra_dict(info).get("include_in_key", True)}

    @classmethod
    def broadcastable_fields(cls) -> set[str]:
        """Return field names marked ``broadcastable=True`` (see :func:`InputField`)."""
        return {name for name, info in cls.model_fields.items() if _extra_dict(info).get("broadcastable")}

    def broadcast_parallel_fields(self, primary_field: str) -> "BaseToolInput":
        """Normalize broadcastable parallel fields to the primary's length, in place.

        A broadcastable field (``InputField(..., broadcastable=True)``) is either supplied
        once (length 1 → broadcast to every item) or once per item (length N → strict 1:1).
        Run this in a ``model_validator(mode="after")`` so every parallel field has
        length N before deduplication, caching, or partitioning. The framework
        then handles broadcast values like any other per-item input.

        ``None`` is left as-is (the field is simply absent from the active parallel group).
        Raises ``ValueError`` on any other length (not 1 and not N).

        Each broadcast slot is an **independent copy** of the sole supplied value (Pydantic
        ``model_copy`` for ``BaseModel`` instances, ``copy.deepcopy`` for anything else,
        ``None`` reused as a singleton). Unlike ``[obj] * n``, separate copies
        allow one mutable slot to change without affecting the others.
        """
        n = len(getattr(self, primary_field))
        for name in self.broadcastable_fields():
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, list):
                raise ValueError(f"Broadcastable field {name!r} must be a list or None, got {type(value).__name__}.")
            if len(value) == n:
                continue
            if len(value) == 1:
                broadcast = [_broadcast_clone(value[0]) for _ in range(n)]
                # mode="after" + validate_assignment=True: bypass re-validation to avoid recursion.
                object.__setattr__(self, name, broadcast)
            else:
                raise ValueError(
                    f"Broadcastable field {name!r} has length {len(value)}; expected 1 (broadcast to all) "
                    f"or {n} (one per {primary_field!r})."
                )
        return self

    def cache_key(self) -> str:
        """Deterministic string for cache key generation, excluding non-key fields."""
        model_dict = self.model_dump(exclude_none=True, exclude=self.cache_exclude_fields())
        return json.dumps(model_dict, sort_keys=True, default=str)

    @classmethod
    def item_cost(cls, item: Any) -> float:  # noqa: ARG003 — required by validator signature
        """Estimated cost of processing a single item (for ToolPool scheduling).

        Override in subclasses to provide cost-aware scheduling. Default is
        uniform cost (1.0), which degrades LPT to round-robin.

        Args:
            item (Any): A single item from the iterable input field.
        """
        return 1.0


# Metadata fields populated by the @tool decorator — these differ between
# runs and are excluded from output comparisons.
OUTPUT_METADATA_FIELDS: set[str] = {
    "tool_id",
    "tool_version",
    "backend",
    "execution_time",
    "timestamp",
    "success",
    "warnings",
    "errors",
    "metadata",
}


class BaseToolOutput(BaseModel, ABC):
    """Base class for all tool outputs with standardized metadata.

    All tools should extend this with tool-specific result fields. Provides
    execution tracking (tool_id, execution_time, timestamp, success, warnings).

    Tool functions can construct outputs without metadata such as ``tool_id``,
    ``execution_time``, and ``success``. The ``@tool`` decorator fills these
    fields when the call completes.

    Attributes:
        tool_id (str | None): Unique tool identifier (e.g., ``"blast-search"``).
        tool_version (str | None): Version of the toolkit that produced the output,
            from its ``versions.yaml``. Suffixed ``+dirty`` when the source no longer
            matches that version. See ``notes/versioning.md``.
        backend (str | None): The backend that produced the output, e.g. ``"reference"``. See
            ``notes/backends.md``.
        execution_time (float | None): Execution time in seconds.
        timestamp (datetime): Execution timestamp.
        success (bool | None): Whether execution succeeded. ``True`` for any
            successful call. ``False`` only when the tool *failed* and
            ``PROTO_CAPTURE_ERRORS=1`` is set; on the default raise path
            failures raise instead of returning an output. See
            ``notes/error-handling.md``.
        warnings (list[str]): Non-fatal warnings generated during execution.
        errors (list[str]): Fatal error messages. Populated only when the
            tool *failed* and the wrapper is in capture mode; empty on
            success and on the default raise path. Each entry is
            ``"TypeName: message"`` followed by the formatted traceback.
            See ``notes/error-handling.md``.
        metadata (dict[str, Any]): Additional tool-specific metadata.

    Example:
        >>> class BLASTOutput(BaseToolOutput):
        ...     hits: list[dict[str, Any]]
        >>> # Metadata fields are populated by the @tool decorator at runtime.
        >>> result = BLASTOutput(hits=[{"accession": "P12345", "evalue": 1e-50}])
    """

    # Universal metadata fields (optional during construction, populated by decorator)
    tool_id: str | None = Field(
        default=None,
        title="Tool ID",
        description="Unique tool identifier (e.g., 'blast-search', 'esm3-embedding')",
    )
    tool_version: str | None = Field(
        default=None,
        title="Tool Version",
        description="Toolkit version from versions.yaml; suffixed '+dirty' if the source has changed",
    )
    backend: str | None = Field(
        default=None,
        title="Execution Backend",
        description="Backend that produced this result, e.g. 'reference'.",
    )
    execution_time: float | None = Field(
        default=None,
        title="Execution Time",
        description="Execution time in seconds",
        ge=0.0,
    )
    timestamp: datetime = Field(
        default_factory=datetime.now,
        title="Timestamp",
        description="Execution timestamp",
    )
    success: bool | None = Field(
        default=None,
        title="Success",
        description="Whether execution succeeded; only False when the PROTO_CAPTURE_ERRORS env var is set.",
    )

    # Optional metadata fields
    warnings: list[str] = Field(
        default_factory=list,
        title="Warnings",
        description="Non-fatal warnings generated during execution",
    )
    errors: list[str] = Field(
        default_factory=list,
        title="Errors",
        description="Fatal error messages; populated only when the PROTO_CAPTURE_ERRORS env var is set.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        title="Tool Metadata",
        description="Additional tool-specific metadata",
    )

    model_config = ConfigDict(
        # Allow serialized computed fields to round-trip.
        extra="ignore",
        arbitrary_types_allowed=True,
        validate_assignment=True,
        use_enum_values=True,
        validate_default=True,
        str_strip_whitespace=True,
        # Surface subclass-narrowing bugs at the construction site.
        revalidate_instances="subclass-instances",
        json_schema_extra={
            "examples": [
                {
                    "tool_id": "blast-search",
                    "tool_version": "1.0.0",
                    "execution_time": 45.2,
                    "timestamp": "2025-10-06T10:30:00Z",
                    "success": True,
                    "warnings": [],
                    "errors": [],
                    "metadata": {"blast_version": "2.14.0", "database_size": 1000000},
                }
            ]
        },
    )

    @model_validator(mode="before")
    @classmethod
    def _warn_on_unexpected_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data

        allowed = set(cls.model_fields)
        allowed.update(cls.model_computed_fields)

        fields = list(cls.model_fields.values()) + list(cls.model_computed_fields.values())
        aliases = [field.alias for field in fields if field.alias is not None]
        allowed.update(aliases)

        extras = sorted(set(data) - allowed)
        if extras:
            warnings.warn(
                f"{cls.__name__} ignoring unexpected output field(s): {', '.join(extras)}",
                stacklevel=2,
            )
        return data

    def __getattr__(self, name: str) -> Any:
        """Fallback attribute lookup.

        Three cases, in order:

        1. **Failure-mode escalation** — if ``name`` is a declared field and
           the tool run failed (``success is False``), raise
           :class:`ToolExecutionError` with the captured error messages.
        2. **Forwarding to Metrics** — walk set fields for any
           :class:`Metrics`-typed value and return ``value[name]`` if
           present. Lets ``output.plddt`` shortcut to
           ``output.metrics["plddt"]`` when the output has a ``Metrics`` field.
        3. **Not found** — raise :class:`AttributeError`.

        Args:
            name (str): Attribute name being looked up.

        Returns:
            Any: The forwarded value if found on a ``Metrics`` field.

        Raises:
            ToolExecutionError: If ``name`` is a declared field but the tool failed.
            AttributeError: If ``name`` resolves nowhere.
        """
        model_fields = self.__class__.model_fields

        # (1) Failure-mode escalation for declared fields.
        if name in model_fields:
            success = object.__getattribute__(self, "__dict__").get("success", True)
            if success is False:
                tool_id = object.__getattribute__(self, "__dict__").get("tool_id", type(self).__name__)
                errors = object.__getattribute__(self, "__dict__").get("errors", [])
                if errors:
                    raise ToolExecutionError(
                        f"{tool_id}: cannot read field {name!r} — tool failed: {' | '.join(errors)}"
                    )
                raise ToolExecutionError(f"{tool_id}: cannot read field {name!r} — tool failed (no errors recorded)")

        # (2) Forward to any Metrics-typed field whose container holds ``name``.
        for field_name in model_fields:
            try:
                value = object.__getattribute__(self, field_name)
            except AttributeError:
                continue
            if isinstance(value, Metrics) and name in value:
                return value[name]

        # (3) Not found.
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __str__(self) -> str:
        """Human-readable string representation with formatted errors."""
        execution_time_str = f"{self.execution_time:.4f}s" if self.execution_time is not None else "N/A"
        tool_id_str = self.tool_id if self.tool_id is not None else "unknown"

        if self.success:
            return f"{tool_id_str}: Success (executed in {execution_time_str})"
        error_section = "\n" + "=" * 80 + "\n"
        error_section += f"{tool_id_str}: TOOL FAILURE after {execution_time_str}\n"
        error_section += "=" * 80 + "\n"
        for i, error in enumerate(self.errors, 1):
            error_section += f"\nError {i}:\n{error}\n"
        if self.warnings:
            error_section += "\nWarnings:\n"
            for warning in self.warnings:
                error_section += f"  - {warning}\n"
        error_section += "=" * 80
        return error_section

    def __repr__(self) -> str:
        """Machine-readable string representation with errors."""
        return f"{self.__class__.__name__}({', '.join(list(self.model_dump().keys()))})"

    @property
    @abstractmethod
    def output_format_options(self) -> list[str]:
        """List of valid file formats for exporting the tool output."""
        return []

    @property
    @abstractmethod
    def output_format_default(self) -> str:
        """Default file format for exporting the tool output."""
        return ""

    @abstractmethod
    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Exports the tool output to a file or directory of files.

        Must be implemented by all subclasses of BaseToolOutput.

        Args:
            export_path (Path | str): Path to the output directory or file location
            file_format (str): Format of the file to export the output to
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def export(
        self,
        name: str,
        export_path: Path | str | None = None,
        file_format: str | None = None,
    ) -> None:
        """Export the tool output to a file or directory containing files.

        Args:
            name (str): Name of the output file or directory (without extension)
            export_path (Path | str | None): Optional path to where the output directory/file will be saved
                If None, the output directory/file will be saved to the current working directory
            file_format (str | None): Format files will be exported to. If None, uses
                default file format (default should be defined by subclass).
        """
        if export_path is None:
            export_path = Path.cwd()
        else:
            os.makedirs(export_path, exist_ok=True)

        if file_format is None:
            file_format = self.output_format_default
        elif file_format not in self.output_format_options:
            raise ValueError(f"Invalid file format: {file_format}. Must be one of: {self.output_format_options}")

        export_path = Path(export_path) / sanitize_field(name)
        self._export_output(export_path, file_format)

    def approx_equal(self, other: "BaseToolOutput", rtol: float = 1e-4, atol: float = 1e-5) -> None:
        """Assert that two tool outputs are approximately equal.

        Compares tool-specific output fields (excluding decorator metadata like
        ``tool_id``, ``execution_time``, ``timestamp``, etc.) with tolerance for
        floating-point differences.

        GPU tools using the same seed produce approximately — not exactly — identical
        results because CUDA operations like ``atomicAdd`` reduce floating-point values
        in non-deterministic order across threads. The results are mathematically
        equivalent but not bit-exact. Observed noise floors: ~1e-5 relative error on
        scalar model outputs (log-likelihoods, embeddings), up to ~1e-3 Å on structure
        coordinates, higher still for MoE models with non-deterministic kernels
        (progen3, alphagenome). Discrete outputs (sequences, labels, structure topology)
        are compared exactly; floating-point outputs (scores, coordinates, pLDDT) use
        the ``rtol`` and ``atol`` defaults below, calibrated to these observed noise
        floors. Tools that drift further are excluded via the ``_SEED_*_EXCLUDED_KEYS``
        sets in ``tests/seed_tests/test_seed_reproducibility.py``.

        Args:
            other (BaseToolOutput): The other output to compare against.
            rtol (float): Relative tolerance for float comparison.
            atol (float): Absolute tolerance for float comparison. ``1e-5`` matches
                the GPU float32 forward-pass noise floor for log-likelihood ratios
                and other small-magnitude scores that cluster near zero.

        Raises:
            AssertionError: If the outputs differ, with the path to the first difference.
        """
        for field_name in type(self).model_fields:
            if field_name in OUTPUT_METADATA_FIELDS:
                continue
            self_val = getattr(self, field_name)
            other_val = getattr(other, field_name)
            _approx_equal_values(self_val, other_val, rtol=rtol, atol=atol, path=f"output.{field_name}")


def _approx_equal_values(a: Any, b: Any, rtol: float, atol: float, path: str) -> None:
    """Recursively compare nested structures with float tolerance.

    Args:
        a (Any): First value.
        b (Any): Second value.
        rtol (float): Relative tolerance for float comparison.
        atol (float): Absolute tolerance for float comparison.
        path (str): Dot-separated path for error messages (e.g. ``output.results[0].score``).

    Raises:
        AssertionError: If values differ, with the path to the first difference.
    """
    if type(a) is not type(b):
        raise AssertionError(f"Type mismatch at {path}: {type(a).__name__} != {type(b).__name__}")

    if isinstance(a, float):
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
            raise AssertionError(f"Float mismatch at {path}: {a} != {b} (rtol={rtol}, atol={atol})")
    elif isinstance(a, dict):
        # Compressed array dicts: decompress both and compare as numpy arrays.
        if is_compressed_array(a) and is_compressed_array(b):
            import numpy as np

            from proto_tools.utils.compressed_array import decompress_array

            arr_a = decompress_array(a)
            arr_b = decompress_array(b)
            if arr_a.shape != arr_b.shape:
                raise AssertionError(f"Shape mismatch at {path}: {arr_a.shape} != {arr_b.shape}")
            if not np.allclose(arr_a, arr_b, rtol=rtol, atol=atol, equal_nan=True):
                max_diff = float(np.max(np.abs(arr_a - arr_b)))
                raise AssertionError(f"Array mismatch at {path}: max_diff={max_diff} (rtol={rtol}, atol={atol})")
            return

        if a.keys() != b.keys():
            raise AssertionError(f"Dict keys differ at {path}: {set(a.keys()) ^ set(b.keys())}")
        for key in a:
            _approx_equal_values(a[key], b[key], rtol, atol, f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(f"Length mismatch at {path}: {len(a)} != {len(b)}")
        for i, (ai, bi) in enumerate(zip(a, b, strict=True)):
            _approx_equal_values(ai, bi, rtol, atol, f"{path}[{i}]")
    elif hasattr(a, "approx_equal"):
        # Explicit per-class override takes precedence over generic recursion.
        try:
            a.approx_equal(b, rtol=rtol, atol=atol)
        except AssertionError as e:
            raise AssertionError(f"At {path}: {e}") from None
    elif isinstance(a, BaseModel):
        # Generic fallback for nested Pydantic models: recurse field-by-field so
        # float drift in nested ``Metrics`` containers is compared with tolerance
        # instead of falling through to bit-exact ``BaseModel.__eq__``. Classes
        # that need custom comparison logic can override this by defining their
        # own ``approx_equal`` method (handled by the branch above).
        for field_name in type(a).model_fields:
            _approx_equal_values(
                getattr(a, field_name),
                getattr(b, field_name),
                rtol,
                atol,
                f"{path}.{field_name}",
            )
        # ``extra="allow"`` models (e.g. ``Metrics`` subclasses) store metric values
        # in ``__pydantic_extra__``. Compare those too so metric drift is caught.
        extra_a = getattr(a, "__pydantic_extra__", None) or {}
        extra_b = getattr(b, "__pydantic_extra__", None) or {}
        if extra_a.keys() != extra_b.keys():
            raise AssertionError(f"Extras keys differ at {path}: {set(extra_a) ^ set(extra_b)}")
        for key in extra_a:
            _approx_equal_values(extra_a[key], extra_b[key], rtol, atol, f"{path}.{key}")
    elif a != b:
        raise AssertionError(f"Value mismatch at {path}: {a!r} != {b!r}")


__all__ = [
    "BaseToolInput",
    "BaseToolOutput",
    "Directionality",
    "InputField",
    "MetricSpec",
    "MetricValue",
    "Metrics",
    "MissingAssetError",
    "ToolExecutionError",
]
