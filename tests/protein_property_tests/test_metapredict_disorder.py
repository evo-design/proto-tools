"""Tests for metapredict disorder prediction."""

import csv

import pytest
from pydantic import ValidationError

from proto_tools.tools.protein_property.metapredict import (
    MetapredictDisorderConfig,
    MetapredictDisorderInput,
    run_metapredict_disorder,
)
from tests.conftest import benchmark_twice, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_ALPHA_SYNUCLEIN = (
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAA"
    "TGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
)
_UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

# ── Validation ────────────────────────────────────────────────────────────────


def test_metapredict_input_normalizes_single_lowercase_string():
    assert MetapredictDisorderInput(sequences=" mkvl ").sequences == ["MKVL"]


def test_metapredict_input_rejects_noncanonical_residue():
    with pytest.raises(ValidationError, match=r"non-canonical residue\(s\) \['X'\] starting at position 3"):
        MetapredictDisorderInput(sequences=["MKXL"])


def test_metapredict_input_rejects_empty_sequence():
    with pytest.raises(ValidationError, match="cannot be empty"):
        MetapredictDisorderInput(sequences=["MKVL", ""])


def test_metapredict_config_effective_threshold_follows_network():
    assert MetapredictDisorderConfig().effective_disorder_threshold == 0.5
    assert MetapredictDisorderConfig(model_checkpoint="V1").effective_disorder_threshold == 0.42
    assert MetapredictDisorderConfig(model_checkpoint="V1", disorder_threshold=0.3).effective_disorder_threshold == 0.3


# ── Output assembly ───────────────────────────────────────────────────────────


def test_metapredict_converts_boundaries_to_one_indexed_inclusive(monkeypatch, tmp_path):
    import proto_tools.tools.protein_property.metapredict.metapredict_disorder as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update(toolkit=toolkit, payload=payload)
        return {
            "predictions": [
                {
                    "disorder": [0.9, 0.8, 0.7, 0.1, 0.2, 0.1],
                    "disordered_domain_boundaries": [[0, 3]],
                    "folded_domain_boundaries": [[3, 6]],
                }
            ]
        }

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_metapredict_disorder(
        MetapredictDisorderInput(sequences=["MEEKLV"]), MetapredictDisorderConfig(model_checkpoint="V1")
    )

    assert captured["toolkit"] == "metapredict"
    assert captured["payload"]["version"] == "V1"
    assert captured["payload"]["disorder_threshold"] == 0.42
    result = output.results[0]
    assert [(r.start, r.end, r.sequence) for r in result.disordered_regions] == [(1, 3, "MEE")]
    assert [(r.start, r.end, r.sequence) for r in result.folded_regions] == [(4, 6, "KLV")]
    assert result.metrics.fraction_disordered == 0.5
    assert result.metrics.num_idrs == 1
    assert result.metrics.mean_disorder == pytest.approx(2.8 / 6)

    output.export(name="mp", export_path=tmp_path, file_format="csv")
    with open(tmp_path / "mp.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["in_idr"] for row in rows] == ["True", "True", "True", "False", "False", "False"]


def test_metapredict_rejects_score_length_mismatch(monkeypatch):
    import proto_tools.tools.protein_property.metapredict.metapredict_disorder as module

    def fake_dispatch(*args, **kwargs):
        return {
            "predictions": [{"disorder": [0.5], "disordered_domain_boundaries": [], "folded_domain_boundaries": []}]
        }

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    with pytest.raises(ValueError, match="returned 1 scores for a 4-residue sequence"):
        run_metapredict_disorder(MetapredictDisorderInput(sequences=["MKVL"]))


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_metapredict_separates_disordered_from_folded_protein():
    """alpha-synuclein's acidic C-terminal tail is called an IDR; folded ubiquitin is not."""
    output = run_metapredict_disorder(MetapredictDisorderInput(sequences=[_ALPHA_SYNUCLEIN, _UBIQUITIN]))

    validate_output(output)
    assert output.tool_id == "metapredict-disorder"
    assert output.disorder_threshold == 0.5
    synuclein, ubiquitin = output.results
    for item, sequence in ((synuclein, _ALPHA_SYNUCLEIN), (ubiquitin, _UBIQUITIN)):
        assert len(item.disorder) == len(sequence)
        assert all(0.0 <= score <= 1.0 for score in item.disorder)
        assert_metrics_in_spec(item.metrics)
    assert synuclein.metrics.mean_disorder > ubiquitin.metrics.mean_disorder + 0.2
    assert any(region.start <= 120 and region.end == len(_ALPHA_SYNUCLEIN) for region in synuclein.disordered_regions)
    assert ubiquitin.metrics.num_idrs == 0


@pytest.mark.uses_env
def test_metapredict_networks_and_minimum_idr_size():
    """Each network runs; a smaller minimum IDR size never calls fewer IDR residues."""
    inputs = MetapredictDisorderInput(sequences=[_ALPHA_SYNUCLEIN])
    means = {}
    for version in ("V1", "V2", "V3"):
        out = run_metapredict_disorder(inputs, MetapredictDisorderConfig(model_checkpoint=version))
        means[version] = out.results[0].metrics.mean_disorder
    assert len(set(means.values())) == 3

    strict = run_metapredict_disorder(inputs, MetapredictDisorderConfig(minimum_idr_size=40)).results[0]
    loose = run_metapredict_disorder(inputs, MetapredictDisorderConfig(minimum_idr_size=5)).results[0]
    assert strict.disorder == loose.disorder
    assert loose.metrics.fraction_disordered >= strict.metrics.fraction_disordered
    assert all(region.end - region.start + 1 >= 40 for region in strict.disordered_regions)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("metapredict-disorder")
@pytest.mark.slow
def test_metapredict_disorder_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark metapredict-disorder: 500 random 500-aa protein sequences on CPU (cold + warm)."""
    inputs = MetapredictDisorderInput(sequences=random_protein_sequences(n=500, length=500, seed=0))
    config = MetapredictDisorderConfig()

    result = benchmark_twice(request, "metapredict", lambda: run_metapredict_disorder(inputs, config))
    validate_output(result)

    assert result.tool_id == "metapredict-disorder"
    assert len(result.results) == 500
    assert all(len(item.disorder) == 500 for item in result.results)
