"""tests/style_consistency_tests/test_metric_spec_consistency.py.

Static consistency checks for ``Metrics`` subclasses across the repo.

Validates that every ``metric_spec`` declaration is well-formed — every entry
has a recognized ``type``, ``min``/``max`` are numeric or ``None``,
``availability`` is a non-empty string, etc. This is a structural check on
spec declarations themselves; value-vs-spec validation on actual tool outputs
lives in each tool's e2e test via ``assert_metrics_in_spec``.

Runs under ``--cpu-only`` in CI — no tool execution, no env builds.
"""

from __future__ import annotations

from typing import Any, get_args

import pytest

from proto_tools.utils.tool_io import CANONICAL_UNITS, Directionality, Metrics

# Recognized spec value types (must match the ``type`` strings in MetricSpec).
_VALID_TYPE_STRINGS = {
    "float",
    "int",
    "bool",
    "list[float]",
    "list[float|None]",
    "list[list[float]]",
}

# Recognized optimization directions, sourced from the ``Directionality`` literal.
_VALID_BETTER_VALUES = set(get_args(Directionality))


def _discover_metrics_subclasses() -> list[type[Metrics]]:
    """Walk ``Metrics.__subclasses__`` recursively (importing ``proto_tools`` first)."""
    import proto_tools  # noqa: F401  — triggers registration of every subclass via tool module imports

    seen: set[type[Metrics]] = set()
    stack: list[type[Metrics]] = [Metrics]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            if sub in seen:
                continue
            seen.add(sub)
            stack.append(sub)
    return sorted(seen, key=lambda c: c.__qualname__)


_METRIC_SUBCLASSES = _discover_metrics_subclasses()
_IDS = [c.__qualname__ for c in _METRIC_SUBCLASSES]

# Metric names whose spec still differs between the tools reporting them, and units still
# spelled outside the canonical vocabulary. Both are shrinking ratchets of debt that predates
# the requirement, not an allowance: adding a name or a unit here needs a reason, and the
# staleness guards below fail once an entry is no longer earning its place.
#
# ``avg_plddt`` is the one that matters most. Half the tools reporting it bound it to 1.0 and
# half to 100.0, so a consumer reading it across tools is comparing two scales under one name,
# and nothing in a schema catches that because both are floats.
_KNOWN_SPEC_CONFLICTS = frozenset(
    {
        "avg_pae",
        "avg_plddt",
        "confidence_score",
        "interface_hbonds",
        "interface_hydrophobicity",
        "pae",
        "sap_score",
        "surface_hydrophobicity",
    }
)

_KNOWN_NON_CANONICAL_UNITS = frozenset(
    {
        "angstrom",  # -> "Å"
        "fraction",  # -> None; a 0-to-1 score is not a quantity of anything
        "log10(IC50 μM)",  # a transformed quantity rather than a unit; needs its own decision
        "percent",  # -> "%"
        "REU/Å^2",  # -> "REU/Å²"
        "Å^2",  # -> "Å²"
    }
)


def _spec_signature(spec: dict[str, Any]) -> tuple[Any, ...]:
    """The parts of a spec that must agree when two tools report the same metric name.

    ``description`` and ``availability`` are deliberately excluded: the same metric may be
    described in a tool's own words and may be present under different conditions, without
    the number meaning anything different.
    """
    return (spec.get("type"), spec.get("min"), spec.get("max"), spec.get("unit"), spec.get("better_values_are"))


def _specs_by_metric_name() -> dict[str, dict[tuple[Any, ...], list[str]]]:
    """Map each metric name to its distinct spec signatures and the classes declaring each."""
    by_name: dict[str, dict[tuple[Any, ...], list[str]]] = {}
    for subclass in _METRIC_SUBCLASSES:
        for metric_name, spec in (subclass.metric_spec or {}).items():
            if not isinstance(spec, dict):
                continue
            by_name.setdefault(metric_name, {}).setdefault(_spec_signature(spec), []).append(subclass.__qualname__)
    return by_name


def _units_in_use() -> dict[str, list[str]]:
    """Map each non-``None`` unit string to the ``Class.metric`` declarations using it."""
    used: dict[str, list[str]] = {}
    for subclass in _METRIC_SUBCLASSES:
        for metric_name, spec in (subclass.metric_spec or {}).items():
            unit = spec.get("unit") if isinstance(spec, dict) else None
            if isinstance(unit, str):
                used.setdefault(unit, []).append(f"{subclass.__qualname__}.{metric_name}")
    return used


def _check_spec_entry(metric_name: str, spec: Any, subclass_name: str) -> None:
    """Validate one ``metric_spec`` entry; raise ``AssertionError`` on any issue."""
    assert isinstance(spec, dict), f"{subclass_name}.metric_spec[{metric_name!r}] must be a dict, got {type(spec)}"

    # type: recognized string
    ty = spec.get("type")
    assert ty in _VALID_TYPE_STRINGS, (
        f"{subclass_name}.metric_spec[{metric_name!r}] has unrecognized type {ty!r}; "
        f"must be one of {sorted(_VALID_TYPE_STRINGS)}"
    )

    # availability: non-empty string when present
    if "availability" in spec:
        avail = spec["availability"]
        assert isinstance(avail, str) and avail.strip(), (
            f"{subclass_name}.metric_spec[{metric_name!r}].availability must be a non-empty string"
        )

    # min / max: numeric or None
    for bound in ("min", "max"):
        if bound in spec:
            value = spec[bound]
            assert value is None or isinstance(value, (int, float)), (
                f"{subclass_name}.metric_spec[{metric_name!r}].{bound} must be numeric or None, got {value!r}"
            )

    # If both bounds present and numeric, min <= max
    lo, hi = spec.get("min"), spec.get("max")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        assert lo <= hi, f"{subclass_name}.metric_spec[{metric_name!r}] has min={lo} > max={hi}"

    # description / unit: string when present
    for key in ("description", "unit"):
        if key in spec:
            value = spec[key]
            assert value is None or isinstance(value, str), (
                f"{subclass_name}.metric_spec[{metric_name!r}].{key} must be a string or None, got {value!r}"
            )

    # better_values_are: recognized direction when present
    if "better_values_are" in spec:
        direction = spec["better_values_are"]
        assert direction in _VALID_BETTER_VALUES, (
            f"{subclass_name}.metric_spec[{metric_name!r}].better_values_are is {direction!r}; "
            f"must be one of {sorted(_VALID_BETTER_VALUES)}"
        )


@pytest.mark.parametrize("metrics_subclass", _METRIC_SUBCLASSES, ids=_IDS)
def test_metric_spec_is_well_formed(metrics_subclass: type[Metrics]) -> None:
    """Every ``Metrics`` subclass has a well-formed ``metric_spec`` ClassVar."""
    spec_map = metrics_subclass.metric_spec
    assert isinstance(spec_map, dict), (
        f"{metrics_subclass.__qualname__}.metric_spec must be a dict, got {type(spec_map)}"
    )
    for metric_name, spec in spec_map.items():
        assert isinstance(metric_name, str) and metric_name, (
            f"{metrics_subclass.__qualname__}.metric_spec has a non-string key: {metric_name!r}"
        )
        _check_spec_entry(metric_name, spec, metrics_subclass.__qualname__)


@pytest.mark.parametrize("metrics_subclass", _METRIC_SUBCLASSES, ids=_IDS)
def test_repo_metrics_declare_direction(metrics_subclass: type[Metrics]) -> None:
    """Every in-repo tool metric declares a valid ``better_values_are`` direction.

    Scoped to ``proto_tools.tools`` subclasses so test-only fixtures are exempt.
    Directionality is metadata consumers rely on, so it must be a deliberate
    per-metric choice rather than silently omitted.
    """
    if not metrics_subclass.__module__.startswith("proto_tools.tools"):
        pytest.skip(f"{metrics_subclass.__qualname__} is not a proto_tools.tools metric")
    for metric_name, spec in metrics_subclass.metric_spec.items():
        direction = spec.get("better_values_are")
        assert direction in _VALID_BETTER_VALUES, (
            f"{metrics_subclass.__qualname__}.metric_spec[{metric_name!r}] is missing a valid "
            f"better_values_are (got {direction!r}); must be one of {sorted(_VALID_BETTER_VALUES)}"
        )


@pytest.mark.parametrize("metrics_subclass", _METRIC_SUBCLASSES, ids=_IDS)
def test_a_spec_metric_is_not_an_untagged_declared_field(metrics_subclass: type[Metrics]) -> None:
    """A ``metric_spec`` entry is a plain extra or a ``MetricField``, never an untagged field.

    ``items``, ``keys`` and ``__contains__`` walk the extras plus the fields tagged by
    ``MetricField``. An untagged declared field is neither: it reads as an attribute while the
    container holds nothing, so ``validate_against_spec`` calls the metric missing. Raw model
    output such as ``logits`` or ``vocab`` is exactly that kind of field, which is why it must
    stay out of ``metric_spec``.
    """
    declared = set(metrics_subclass.model_fields) - set(Metrics.model_fields)
    untagged = declared - set(metrics_subclass._metric_field_names)
    shadowed = sorted(untagged & set(metrics_subclass.metric_spec))
    assert not shadowed, (
        f"{metrics_subclass.__qualname__} declares {shadowed} as untagged Pydantic field(s) and in "
        "metric_spec; declare them with MetricField, or drop the field so the value is stored as a metric"
    )


@pytest.mark.parametrize("metrics_subclass", _METRIC_SUBCLASSES, ids=_IDS)
def test_primary_metric_names_a_metric_the_class_declares(metrics_subclass: type[Metrics]) -> None:
    """A class-level ``primary_metric`` default names one of that class's own metrics.

    ``primary_value`` reads the headline number by this name, so a stale one does not raise
    anywhere; it quietly reports nothing, and every consumer ranking on it silently loses its
    ranking key.
    """
    default = metrics_subclass.model_fields["primary_metric"].default
    if not isinstance(default, str):
        return
    known = set(metrics_subclass.metric_spec) | set(metrics_subclass._metric_field_names)
    assert default in known, (
        f"{metrics_subclass.__qualname__}.primary_metric is {default!r}, which it does not declare; "
        f"known metrics are {sorted(known)}"
    )


def test_a_shared_metric_name_means_the_same_thing_in_every_tool() -> None:
    """One metric name carries one type, range, unit and direction across every tool reporting it.

    This is the check a schema cannot make. Two tools reporting ``avg_plddt`` as a float say
    nothing about whether either is on 0 to 1, so a consumer averaging them, thresholding them or
    plotting them together is comparing scales rather than values, and no type error is ever
    raised. ``description`` and ``availability`` are allowed to differ, since wording and
    presence conditions do not change what the number is.
    """
    offenders: list[str] = []
    for metric_name, variants in sorted(_specs_by_metric_name().items()):
        if len(variants) == 1 or metric_name in _KNOWN_SPEC_CONFLICTS:
            continue
        rendered = "; ".join(
            f"{dict(zip(('type', 'min', 'max', 'unit', 'better_values_are'), signature, strict=True))} "
            f"in {', '.join(sorted(classes))}"
            for signature, classes in sorted(variants.items(), key=lambda kv: -len(kv[1]))
        )
        offenders.append(f"{metric_name}: {rendered}")
    assert not offenders, "metric names whose meaning differs between tools:\n  " + "\n  ".join(offenders)


def test_every_unit_is_in_the_canonical_vocabulary() -> None:
    """Units come from :data:`CANONICAL_UNITS`, so one quantity has one spelling.

    ``Å`` and ``angstrom`` are the same unit written twice, and a reader grouping by unit sees
    two. A dimensionless 0-to-1 score takes ``None`` rather than a word like ``fraction``.
    """
    offenders = sorted(
        f"{unit!r} in {', '.join(sorted(where)[:4])}{'...' if len(where) > 4 else ''}"
        for unit, where in _units_in_use().items()
        if unit not in CANONICAL_UNITS and unit not in _KNOWN_NON_CANONICAL_UNITS
    )
    assert not offenders, (
        "units outside CANONICAL_UNITS:\n  "
        + "\n  ".join(offenders)
        + f"\nCanonical units are {sorted(CANONICAL_UNITS)}; add the unit to that vocabulary only if it "
        "is genuinely a new quantity."
    )


def test_the_known_conflict_ratchets_hold_nothing_stale() -> None:
    """Every ratchet entry still describes a real problem, so the lists shrink and never linger.

    Without this, a name stays listed after it is fixed and the suite stops noticing when it
    regresses, which is the failure mode a ratchet is supposed to prevent.
    """
    variants = _specs_by_metric_name()
    resolved = sorted(name for name in _KNOWN_SPEC_CONFLICTS if len(variants.get(name, {})) <= 1)
    assert not resolved, (
        f"_KNOWN_SPEC_CONFLICTS lists {resolved}, which no longer conflict (or are no longer declared "
        "anywhere); drop them so a regression fails this suite again"
    )

    units = _units_in_use()
    unused = sorted(unit for unit in _KNOWN_NON_CANONICAL_UNITS if unit not in units)
    assert not unused, f"_KNOWN_NON_CANONICAL_UNITS lists {unused}, which nothing uses any more; drop them"
    now_canonical = sorted(unit for unit in _KNOWN_NON_CANONICAL_UNITS if unit in CANONICAL_UNITS)
    assert not now_canonical, (
        f"_KNOWN_NON_CANONICAL_UNITS lists {now_canonical}, which CANONICAL_UNITS now accepts; drop them"
    )
