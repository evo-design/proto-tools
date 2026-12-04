"""Tests for the AIUPred disorder prediction tool."""

import csv
import json

import pytest

from proto_tools.tools import (
    AIUPredPredictConfig,
    AIUPredPredictInput,
    AIUPredPrediction,
    AIUPredPredictOutput,
    AIUPredRegion,
    run_aiupred_predict,
)
from tests.conftest import benchmark_twice, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

# Human p53 transactivation domain (residues 1-60), intrinsically disordered.
_P53_TAD = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"
# Hen egg-white lysozyme (UniProt P00698, mature chain), a compact globular fold.
_LYSOZYME = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"

# ── Validation ───────────────────────────────────────────────────────────────


def test_aiupred_input_normalizes_single_sequence():
    """A bare string becomes a one-element list."""
    assert AIUPredPredictInput(sequences=_P53_TAD).sequences == [_P53_TAD]


def test_aiupred_input_accepts_unknown_residue_x():
    """``X`` is in AIUPred's tokenizer alphabet, so it is accepted."""
    assert AIUPredPredictInput(sequences=["MKXLV"]).sequences == ["MKXLV"]


def test_aiupred_input_rejects_lowercase():
    """Upstream would silently score lowercase residues as unknown, so they are rejected."""
    with pytest.raises(ValueError, match=r"invalid character\(s\) \['k', 'm'\] starting at position 1"):
        AIUPredPredictInput(sequences=["mkTL"])


def test_aiupred_input_rejects_empty_sequence():
    """An empty sequence has no residues to score."""
    with pytest.raises(ValueError, match=r"sequences\[1\]: cannot be empty"):
        AIUPredPredictInput(sequences=["MKTL", ""])


def test_aiupred_input_rejects_empty_list():
    """At least one sequence is required."""
    with pytest.raises(ValueError, match="at least one sequence"):
        AIUPredPredictInput(sequences=[])


# ── Export ───────────────────────────────────────────────────────────────────


def _toy_output() -> AIUPredPredictOutput:
    """A two-sequence output with hand-written profiles, one of them in redox mode."""
    return AIUPredPredictOutput(
        predictions=[
            AIUPredPrediction(sequence="MKT", disorder=[0.9, 0.6, 0.2], mean_disorder=0.567, disordered_fraction=0.667),
            AIUPredPrediction(
                sequence="CCAA",
                disorder=[0.1, 0.2, 0.3, 0.4],
                redox_plus_disorder=[0.7, 0.8, 0.9, 0.6],
                redox_regions=[AIUPredRegion(start=2, end=3)],
                mean_disorder=0.25,
                disordered_fraction=0.0,
            ),
        ]
    )


def test_export_tsv(tmp_path):
    """The TSV has one row per residue, with 1-indexed positions and region flags only in redox mode."""
    _toy_output().export(name="aiupred", export_path=tmp_path, file_format="tsv")
    with (tmp_path / "aiupred.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 7
    assert rows[0]["position"] == "1"
    assert rows[0]["redox_region"] == ""
    assert [row["redox_region"] for row in rows[3:]] == ["0", "1", "1", "0"]


def test_export_json(tmp_path):
    """The JSON export keeps the metric extras next to the profiles."""
    _toy_output().export(name="aiupred", export_path=tmp_path, file_format="json")
    data = json.loads((tmp_path / "aiupred.json").read_text())
    assert data["predictions"][0]["mean_disorder"] == pytest.approx(0.567)
    assert data["predictions"][1]["redox_regions"] == [{"start": 2, "end": 3}]


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_gpu
def test_aiupred_predict_separates_disordered_from_folded():
    """The p53 TAD scores as disordered and lysozyme as ordered, with aligned profiles."""
    result = run_aiupred_predict(AIUPredPredictInput(sequences=[_P53_TAD, _LYSOZYME]))

    assert result.success
    assert result.tool_id == "aiupred-predict"
    assert_metrics_in_spec(result)
    tad, lysozyme = result.predictions
    assert len(tad.disorder) == len(_P53_TAD)
    assert len(lysozyme.disorder) == len(_LYSOZYME)
    assert tad.mean_disorder > 0.5 > lysozyme.mean_disorder
    assert tad.binding is None and tad.linker is None and tad.redox_regions is None


@pytest.mark.uses_gpu
def test_aiupred_predict_all_profiles():
    """Binding, linker and redox profiles appear when requested, and redox regions are in range."""
    config = AIUPredPredictConfig(predict_binding=True, predict_linker=True, redox=True)
    result = run_aiupred_predict(AIUPredPredictInput(sequences=[_LYSOZYME]), config)

    prediction = result.predictions[0]
    assert_metrics_in_spec(result)
    for profile in (prediction.binding, prediction.linker, prediction.redox_plus_disorder):
        assert profile is not None
        assert len(profile) == len(_LYSOZYME)
        assert all(0.0 <= value <= 1.0 for value in profile)
    assert prediction.redox_regions is not None
    assert all(1 <= region.start <= region.end <= len(_LYSOZYME) for region in prediction.redox_regions)
    assert "mean_binding" in prediction


@pytest.mark.uses_gpu
def test_aiupred_predict_cpu_matches_gpu():
    """CPU and GPU runs agree up to float noise."""
    inputs = AIUPredPredictInput(sequences=[_P53_TAD])
    gpu = run_aiupred_predict(inputs, AIUPredPredictConfig(device="cuda"))
    cpu = run_aiupred_predict(inputs, AIUPredPredictConfig(device="cpu"))
    assert cpu.predictions[0].disorder == pytest.approx(gpu.predictions[0].disorder, abs=1e-4)


@pytest.mark.uses_gpu
def test_aiupred_predict_long_sequence_is_chunked():
    """A sequence longer than upstream's 1,000-residue chunk still yields one score per residue."""
    sequence = random_protein_sequences(1, 1500, seed=3)[0]
    result = run_aiupred_predict(AIUPredPredictInput(sequences=[sequence]), AIUPredPredictConfig(predict_binding=True))
    prediction = result.predictions[0]
    assert len(prediction.disorder) == 1500
    assert prediction.binding is not None and len(prediction.binding) == 1500


@pytest.mark.benchmark("aiupred-predict")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_aiupred_predict_benchmark(request: pytest.FixtureRequest):
    """Benchmark disorder plus binding on a batch of 300-residue proteins (cold + warm)."""
    sequences = random_protein_sequences(64, 300, seed=0)
    config = AIUPredPredictConfig(predict_binding=True)

    result = benchmark_twice(
        request,
        "aiupred",
        lambda: run_aiupred_predict(AIUPredPredictInput(sequences=sequences), config),
    )

    assert result.tool_id == "aiupred-predict"
    assert len(result.predictions) == len(sequences)
