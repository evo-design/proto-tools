"""Unit tests for the ``Metrics`` container in ``proto_tools/utils/tool_io.py``.

Covers dual attribute/mapping access, ``None``-stripping at construction,
``primary_value``, ``update``, and ``validate_against_spec`` (presence, type
enforcement, and element-wise bounds).
"""

from __future__ import annotations

import math
from typing import ClassVar

import pytest

from proto_tools.utils.canonical_metrics import (
    confidence_metric,
    count_metric,
    distance_metric,
    energy_metric,
    percentage_metric,
)
from proto_tools.utils.standalone_helpers_source.standalone_helpers.scoring import (
    log_likelihood_metrics,
)
from proto_tools.utils.tool_io import (
    CANONICAL_UNITS,
    MetricField,
    Metrics,
    MetricSpec,
    chooses_primary_metric,
    walk_metrics,
)


class _SampleMetrics(Metrics):
    """Subclass with mixed scalar and per-position metric specs."""

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "perplexity": {
            "availability": "always",
            "type": "float",
            "min": 1.0,
            "max": None,
            "better_values_are": "lower",
        },
        "log_likelihood": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": 0.0,
            "better_values_are": "higher",
        },
        "optional_score": {
            "availability": "depends on input",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "per_position": {
            "availability": "always",
            "type": "list[float|None]",
            "min": -10.0,
            "max": 0.0,
            "better_values_are": "higher",
        },
    }
    primary_metric: str | None = "perplexity"


class _IntMetrics(Metrics):
    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "count": {
            "availability": "always",
            "type": "int",
            "min": 0,
            "max": None,
            "better_values_are": "context-dependent",
        },
    }


class _BoolMetrics(Metrics):
    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "flag": {
            "availability": "always",
            "type": "bool",
            "min": None,
            "max": None,
            "better_values_are": "context-dependent",
        },
    }


class _ListMetrics(Metrics):
    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "scores": {
            "availability": "always",
            "type": "list[float]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
    }


class _MatrixMetrics(Metrics):
    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "matrix": {
            "availability": "always",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "context-dependent",
        },
    }


# ── Dual access ──────────────────────────────────────────────────────────────


def test_attribute_and_mapping_access_agree():
    m = _SampleMetrics(perplexity=2.5, log_likelihood=-3.0, per_position=[-1.0, -2.0])
    assert m.perplexity == 2.5
    assert m["perplexity"] == 2.5
    assert "perplexity" in m
    assert set(m.keys()) == {"perplexity", "log_likelihood", "per_position"}
    assert dict(m.items())["log_likelihood"] == -3.0


def test_setitem_round_trips():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0])
    m["new_metric"] = 42.0
    assert m["new_metric"] == 42.0
    assert m.new_metric == 42.0


def test_get_returns_default_for_missing():
    m = _SampleMetrics(perplexity=1.5, log_likelihood=-1.0, per_position=[-1.0])
    assert m.get("optional_score") is None
    assert m.get("optional_score", 0.5) == 0.5


def test_none_values_stripped_at_construction():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0], optional_score=None)
    assert "optional_score" not in m


def test_iter_and_len_walk_extras_only():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0])
    assert len(m) == 3
    assert sorted(iter(m)) == ["log_likelihood", "per_position", "perplexity"]


def test_update_merges_extras():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0])
    other = _SampleMetrics(perplexity=3.0, log_likelihood=-2.0, per_position=[-2.0], optional_score=0.5)
    m.update(other)
    assert m["perplexity"] == 3.0
    assert m["optional_score"] == 0.5


def test_update_accepts_plain_mapping():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0])
    m.update({"perplexity": 4.0, "optional_score": 0.25})
    assert m["perplexity"] == 4.0
    assert m["optional_score"] == 0.25


def test_primary_value_resolves_to_named_metric():
    m = _SampleMetrics(perplexity=2.5, log_likelihood=-1.0, per_position=[-1.0])
    assert m.primary_value == 2.5


def test_primary_value_none_when_metric_missing():
    class _NoPrimary(Metrics):
        metric_spec: ClassVar[dict[str, MetricSpec]] = {}
        primary_metric: str | None = "missing_key"

    assert _NoPrimary().primary_value is None


def test_getitem_raises_keyerror_for_missing():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0])
    with pytest.raises(KeyError):
        _ = m["does_not_exist"]


# ── validate_against_spec: presence ──────────────────────────────────────────


def test_validate_raises_when_always_metric_missing():
    m = _SampleMetrics(perplexity=2.5, per_position=[-1.0])
    with pytest.raises(AssertionError, match=r"log_likelihood.*always-available"):
        m.validate_against_spec()


# ── validate_against_spec: bounds ────────────────────────────────────────────


def test_validate_raises_below_min():
    m = _SampleMetrics(perplexity=0.5, log_likelihood=-1.0, per_position=[-1.0])
    with pytest.raises(AssertionError, match=r"perplexity.*below declared min 1\.0"):
        m.validate_against_spec()


def test_validate_raises_above_max():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=5.0, per_position=[-1.0])
    with pytest.raises(AssertionError, match=r"log_likelihood.*above declared max 0\.0"):
        m.validate_against_spec()


def test_validate_skips_undeclared_metrics():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0], undeclared=999.0)
    m.validate_against_spec()


def test_validate_list_metric_element_wise():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0, -100.0])
    with pytest.raises(AssertionError, match=r"per_position.*index 1.*below declared min"):
        m.validate_against_spec()


def test_validate_list_metric_tolerates_none_gaps():
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[None, -1.0, None, -2.0])
    m.validate_against_spec()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_validate_rejects_non_finite_scalar(bad: float):
    m = _SampleMetrics(perplexity=bad, log_likelihood=-1.0, per_position=[-1.0])
    with pytest.raises(AssertionError, match=r"perplexity.*not finite"):
        m.validate_against_spec()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_validate_rejects_non_finite_list_element(bad: float):
    m = _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0, bad])
    with pytest.raises(AssertionError, match=r"per_position.*index 1.*not finite"):
        m.validate_against_spec()


def test_validate_nested_list_bounds():
    _MatrixMetrics(matrix=[[0.1, 0.5], [0.2, 0.9]]).validate_against_spec()
    with pytest.raises(AssertionError, match="matrix"):
        _MatrixMetrics(matrix=[[0.1, 0.5], [0.2, 1.5]]).validate_against_spec()


# ── validate_against_spec: types ────────────────────────────────────────────


def test_validate_type_scalar():
    """Type enforcement for float, int, and bool — including the bool-subclasses-int trap."""
    # int accepted for "float" spec
    _SampleMetrics(perplexity=2.5, log_likelihood=-3, per_position=[-1.0]).validate_against_spec()
    # wrong types rejected for each scalar spec
    with pytest.raises(AssertionError, match=r"'float'"):
        _SampleMetrics(perplexity="bad", log_likelihood=-1.0, per_position=[-1.0]).validate_against_spec()
    with pytest.raises(AssertionError, match=r"bool.*'float'"):
        _SampleMetrics(perplexity=True, log_likelihood=-1.0, per_position=[-1.0]).validate_against_spec()
    with pytest.raises(AssertionError, match=r"float.*'int'"):
        _IntMetrics(count=3.14).validate_against_spec()
    with pytest.raises(AssertionError, match=r"bool.*'int'"):
        _IntMetrics(count=True).validate_against_spec()
    _BoolMetrics(flag=True).validate_against_spec()
    with pytest.raises(AssertionError, match=r"int.*'bool'"):
        _BoolMetrics(flag=1).validate_against_spec()


def test_validate_type_list():
    """Type enforcement for list[float], list[float|None], and list[list[float]]."""
    with pytest.raises(AssertionError, match=r"None.*'list\[float\]'"):
        _ListMetrics(scores=[0.5, None, 0.9]).validate_against_spec()
    with pytest.raises(AssertionError, match=r"'list\[float\]'"):
        _ListMetrics(scores=0.5).validate_against_spec()
    # list[float|None] accepts None but rejects non-numeric types
    with pytest.raises(AssertionError, match=r"str.*'list\[float\|None\]'"):
        _SampleMetrics(perplexity=2.0, log_likelihood=-1.0, per_position=[-1.0, "bad"]).validate_against_spec()
    with pytest.raises(AssertionError, match=r"matrix\[1\].*str"):
        _MatrixMetrics(matrix=[[0.1], ["bad"]]).validate_against_spec()
    with pytest.raises(AssertionError, match=r"expects inner list"):
        _MatrixMetrics(matrix=[0.5, 0.6]).validate_against_spec()


# ============================================================================
# log_likelihood_metrics helper
# ============================================================================
def test_log_likelihood_metrics_returns_canonical_triple():
    """Helper derives the full ``{ll, avg_ll, perplexity}`` triple from ``(avg, seq_len)``."""
    m = log_likelihood_metrics(avg_log_likelihood=-2.0, seq_len=100)
    assert m == {
        "log_likelihood": pytest.approx(-200.0),
        "avg_log_likelihood": pytest.approx(-2.0),
        "perplexity": pytest.approx(math.exp(2.0)),
    }


def test_log_likelihood_metrics_satisfies_scoring_spec():
    """The triple validates against the three shared scoring-metrics specs."""
    from proto_tools.tools.causal_models.shared_data_models import CausalModelScoringMetrics
    from proto_tools.tools.inverse_folding.shared_data_models import InverseFoldingScoringMetrics
    from proto_tools.tools.masked_models.shared_data_models import MaskedModelScoringMetrics

    triple = log_likelihood_metrics(avg_log_likelihood=-1.5, seq_len=50)
    for cls in (CausalModelScoringMetrics, MaskedModelScoringMetrics, InverseFoldingScoringMetrics):
        cls(**triple).validate_against_spec()


# ============================================================================
# Typed cloud round-trip (metric_type tag)
# ============================================================================
def test_metric_type_tag_stamped_and_dumped_on_subclass():
    """A subclass stamps its own class name into ``metric_type`` and serializes it."""
    m = _SampleMetrics(perplexity=3.0)
    assert m.metric_type == "_SampleMetrics"
    assert m.model_dump()["metric_type"] == "_SampleMetrics"


def test_base_metrics_rebuilds_concrete_subtype_from_dump():
    """Validating a subclass dump against base ``Metrics`` rebuilds the concrete subtype (cloud round-trip)."""
    rebuilt = Metrics.model_validate(_SampleMetrics(perplexity=3.0, log_likelihood=-1.0).model_dump())
    assert isinstance(rebuilt, _SampleMetrics)
    assert rebuilt["perplexity"] == 3.0
    assert rebuilt["log_likelihood"] == -1.0


def test_metric_type_tag_is_not_exposed_as_a_metric():
    """The ``metric_type`` tag is a declared field, so it never appears in metric iteration."""
    m = _SampleMetrics(perplexity=3.0, custom=1.0)
    assert "metric_type" not in m
    assert "metric_type" not in list(m.keys())


# ── MetricField: typed metrics that still behave as container entries ─────────


class _TaggedMetrics(Metrics):
    """Subclass declaring its metrics as typed fields rather than spec entries."""

    avg_plddt: float | None = MetricField(
        better_values_are="higher", min_value=0.0, max_value=1.0, description="Mean pLDDT."
    )
    iptm: float | None = MetricField(
        better_values_are="higher",
        min_value=0.0,
        max_value=1.0,
        availability="multi-chain input only",
        description="Interface pTM.",
    )
    logits: list[list[float]] | None = None  # raw model output, deliberately not a metric


def test_a_metric_field_is_walked_by_the_container_but_a_plain_field_is_not():
    """The tag, not the fact of being declared, is what makes a field a metric."""
    metrics = _TaggedMetrics(avg_plddt=0.91, logits=[[0.1, 0.2]])

    assert list(metrics.items()) == [("avg_plddt", 0.91)]
    assert "avg_plddt" in metrics
    assert "logits" not in metrics
    assert metrics.logits == [[0.1, 0.2]], "a payload field still reads as an attribute"


def test_an_unpopulated_metric_field_is_absent_rather_than_none():
    """A monomer has no ipTM, which is not the same as reporting a null one."""
    metrics = _TaggedMetrics(avg_plddt=0.8)

    assert "iptm" not in metrics
    assert metrics.iptm is None, "the attribute still answers, so callers need no hasattr dance"
    assert "iptm" not in metrics.model_dump(), "a dump that carried null ipTM would disagree with items()"
    with pytest.raises(KeyError):
        _ = metrics["iptm"]


def test_the_spec_is_derived_from_the_field_including_its_type():
    """Declaring the field is the whole declaration; the spec is not retyped beside it."""
    spec = _TaggedMetrics.metric_spec["avg_plddt"]

    assert spec["type"] == "float", "derived from the annotation rather than written out again"
    assert (spec["min"], spec["max"]) == (0.0, 1.0)
    assert spec["unit"] is None
    assert spec["better_values_are"] == "higher"
    assert _TaggedMetrics.metric_spec["iptm"]["availability"] == "multi-chain input only"


def test_setting_a_metric_field_by_key_reaches_the_field_not_an_extra():
    """Otherwise the same name would exist twice, as a field and as a shadowing extra."""
    metrics = _TaggedMetrics(avg_plddt=0.5)
    metrics["iptm"] = 0.77

    assert metrics.iptm == 0.77
    assert (metrics.__pydantic_extra__ or {}) == {}
    assert dict(metrics.items()) == {"avg_plddt": 0.5, "iptm": 0.77}


def test_metric_fields_keep_declaration_order_through_subclassing():
    """Order is what docs and items() report, so a parent's metrics come before a child's."""

    class _Child(_TaggedMetrics):
        ptm: float | None = MetricField(better_values_are="higher", min_value=0.0, max_value=1.0)

    assert _Child._metric_field_names == ("avg_plddt", "iptm", "ptm")
    child = _Child(ptm=0.4, iptm=0.3, avg_plddt=0.2)
    assert list(child.items()) == [("avg_plddt", 0.2), ("iptm", 0.3), ("ptm", 0.4)]


def test_declaring_a_metric_twice_raises_rather_than_picking_a_winner():
    """A MetricField and a hand-written spec entry for one name would drift apart silently."""
    with pytest.raises(TypeError, match="both as a MetricField and in metric_spec"):

        class _Contradictory(Metrics):
            metric_spec: ClassVar[dict[str, MetricSpec]] = {
                "score": {
                    "description": "Score.",
                    "availability": "always",
                    "type": "float",
                    "min": 0.0,
                    "max": 1.0,
                    "unit": None,
                    "better_values_are": "higher",
                }
            }
            score: float | None = MetricField(better_values_are="higher")


def test_a_tagged_metric_survives_a_round_trip_as_its_own_type():
    """The dump carries no class identity beyond the tag, so the field must come back a field."""
    original = _TaggedMetrics(avg_plddt=0.91, iptm=0.42)

    restored = Metrics.model_validate(original.model_dump())

    assert type(restored) is _TaggedMetrics
    assert restored.avg_plddt == 0.91
    assert dict(restored.items()) == {"avg_plddt": 0.91, "iptm": 0.42}
    assert (restored.__pydantic_extra__ or {}) == {}, "restored as declared fields, not as extras"


def test_the_canonical_factories_agree_with_the_vocabulary():
    """The factories exist to stop a shared metric being declared two ways, so pin their shapes."""

    class _Canonical(Metrics):
        plddt: float | None = confidence_metric("Mean pLDDT.")
        pae: float | None = distance_metric("Mean predicted aligned error.", max_value=32.0)
        dg: float | None = energy_metric("Binding energy.")
        helix_pct: float | None = percentage_metric("Helix content.")
        hbonds: int | None = count_metric("Interface hydrogen bonds.", better_values_are="higher")

    spec = _Canonical.metric_spec
    assert (spec["plddt"]["min"], spec["plddt"]["max"], spec["plddt"]["unit"]) == (0.0, 1.0, None)
    assert (spec["pae"]["max"], spec["pae"]["unit"], spec["pae"]["better_values_are"]) == (32.0, "Å", "lower")
    assert (spec["dg"]["unit"], spec["dg"]["better_values_are"]) == ("REU", "lower")
    assert (spec["helix_pct"]["max"], spec["helix_pct"]["unit"]) == (100.0, "%")
    assert (spec["hbonds"]["type"], spec["hbonds"]["unit"], spec["hbonds"]["min"]) == ("int", "count", 0)
    assert {spec[name]["unit"] for name in spec} - {None} <= CANONICAL_UNITS


# ── primary_metric_for: a headline that depends on the run ───────────────────


class _ModalMetrics(Metrics):
    """Emits disjoint metrics per mode, so its headline has to follow the config."""

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "perplexity": {
            "availability": "masked mode only",
            "type": "float",
            "min": 1.0,
            "max": None,
            "better_values_are": "lower",
        },
        "confidence": {
            "availability": "single-pass mode only",
            "type": "float",
            "min": None,
            "max": 0.0,
            "better_values_are": "higher",
        },
    }

    @classmethod
    def primary_metric_for(cls, _inputs, config):
        return "confidence" if getattr(config, "mode", None) == "confidence" else "perplexity"


def test_the_base_hook_leaves_the_headline_alone():
    assert Metrics.primary_metric_for(None, None) is None


def test_only_a_class_that_declares_the_hook_counts_as_choosing():
    """Guards the classmethod trap: ``cls.hook is Base.hook`` is False even for the base."""
    assert chooses_primary_metric(_ModalMetrics)
    assert not chooses_primary_metric(_SampleMetrics)  # fixed default, must stay untouched
    assert not chooses_primary_metric(Metrics)


def test_an_override_is_found_through_an_intermediate_subclass():
    class _Derived(_ModalMetrics):
        pass

    assert chooses_primary_metric(_Derived)


def test_a_per_run_headline_must_name_a_metric_the_run_emitted():
    m = _ModalMetrics(confidence=-0.4)
    m.primary_metric = "perplexity"  # what a stale fixed default leaves behind
    with pytest.raises(AssertionError, match=r"primary_metric is 'perplexity'.*did not emit"):
        m.validate_against_spec()


def test_a_fixed_headline_is_exempt_from_that_check():
    """A class with no hook keeps today's behaviour, so one toolkit cannot break another."""

    class _Fixed(Metrics):
        metric_spec: ClassVar[dict[str, MetricSpec]] = {}
        primary_metric: str | None = "missing_key"

    _Fixed().validate_against_spec()


def test_no_headline_at_all_is_a_valid_answer():
    m = _ModalMetrics(confidence=-0.4)
    m.primary_metric = None
    m.validate_against_spec()
    assert m.primary_value is None


def test_walk_metrics_finds_containers_the_registry_must_stamp():
    """The registry stamps whatever this yields, so both output shapes must be reached."""
    from pydantic import BaseModel

    class _Item(BaseModel):
        metrics: Metrics

    class _Output(BaseModel):
        scores: list[Metrics]
        items: list[_Item]

    direct, nested = _ModalMetrics(confidence=-0.1), _ModalMetrics(confidence=-0.2)
    found = list(walk_metrics(_Output(scores=[direct], items=[_Item(metrics=nested)])))
    assert found == [direct, nested]
