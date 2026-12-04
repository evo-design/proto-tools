"""Tests for the AkitaV2 contact-map prediction tool."""

import random

import numpy as np
import pytest

from proto_tools.tools.sequence_scoring.akitav2 import (
    AkitaV2PredictConfig,
    AkitaV2PredictInput,
    AkitaV2Prediction,
    AkitaV2PredictOutput,
    run_akitav2_predict,
)
from proto_tools.tools.sequence_scoring.akitav2.akitav2_predict import (
    AKITAV2_SEQUENCE_LENGTH,
    HUMAN_TARGETS,
    MOUSE_TARGETS,
)
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.tool_infra_tests.test_export_functionality import (
    validate_export_output,
    validate_output,
)

_persistent_tool = make_persistent_fixture("akitav2", gpu=False)

_UT_LENGTH = 130305  # numpy.triu_indices(512, 2)


def _random_sequence(seed: int) -> str:
    return "".join(random.Random(seed).choices("ACGT", k=AKITAV2_SEQUENCE_LENGTH))


def _reverse_complement(seq: str) -> str:
    return seq[::-1].translate(str.maketrans("ACGT", "TGCA"))


# ── Input / config validation ────────────────────────────────────────────


def test_input_rejects_wrong_length():
    with pytest.raises(ValueError, match="exactly 1310720 bp"):
        AkitaV2PredictInput(sequences=["ACGT" * 1000])


def test_input_rejects_non_dna():
    with pytest.raises(ValueError, match="only A, C, G, T or N"):
        AkitaV2PredictInput(sequences=["R" * AKITAV2_SEQUENCE_LENGTH])


def test_config_rejects_large_shift():
    with pytest.raises(ValueError, match="ensemble_shifts"):
        AkitaV2PredictConfig(ensemble_shifts=[0, 4096])


# ── Data model ────────────────────────────────────────────────────────────


def test_to_matrix_is_symmetric_with_nan_diagonal():
    values = np.arange(_UT_LENGTH, dtype="float32")
    pred = AkitaV2Prediction(sequence_id="seq_0", targets=["HFF"], upper_tri=[values.tolist()])
    matrix = pred.to_matrix("HFF")
    assert matrix.shape == (512, 512)
    assert np.isnan(matrix[10, 10]) and np.isnan(matrix[10, 11])
    assert matrix[0, 2] == 0 and matrix[2, 0] == 0
    assert np.array_equal(np.nan_to_num(matrix), np.nan_to_num(matrix.T))


# ── Export ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_output():
    pred = AkitaV2Prediction(sequence_id="seq_0", targets=["HFF"], upper_tri=[[0.0] * _UT_LENGTH])
    return AkitaV2PredictOutput(results=[pred])


def test_export_npz(sample_output, tmp_path):
    sample_output.export(name="akitav2", export_path=str(tmp_path), file_format="npz")
    data = np.load(tmp_path / "akitav2.npz")
    assert data["seq_0"].shape == (1, _UT_LENGTH)


def test_export_json(sample_output, tmp_path):
    sample_output.export(name="akitav2", export_path=str(tmp_path), file_format="json")
    assert validate_export_output(tmp_path / "akitav2.json")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_akitav2_human_and_mouse_heads():
    """Both heads return one 130,305-value upper triangle per target."""
    inputs = AkitaV2PredictInput(sequences=[_random_sequence(0)])
    human = run_akitav2_predict(inputs, AkitaV2PredictConfig(species="human"))
    validate_output(human)
    assert human.results[0].targets == HUMAN_TARGETS
    assert np.asarray(human.results[0].upper_tri).shape == (5, _UT_LENGTH)
    mouse = run_akitav2_predict(inputs, AkitaV2PredictConfig(species="mouse"))
    assert np.asarray(mouse.results[0].upper_tri).shape == (6, _UT_LENGTH)
    assert mouse.results[0].targets == MOUSE_TARGETS
    assert np.isfinite(np.asarray(human.results[0].upper_tri)).all()


@pytest.mark.uses_env
def test_akitav2_rc_ensemble_is_strand_symmetric():
    """With ensemble_rc, a sequence and its reverse complement give mirrored maps."""
    seq = _random_sequence(1)
    config = AkitaV2PredictConfig(ensemble_rc=True)
    result = run_akitav2_predict(AkitaV2PredictInput(sequences=[seq, _reverse_complement(seq)]), config)
    forward = result.results[0].to_matrix(0)
    reverse = result.results[1].to_matrix(0)
    np.testing.assert_allclose(np.nan_to_num(forward), np.nan_to_num(reverse[::-1, ::-1]), atol=1e-4)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("akitav2-predict")
@pytest.mark.slow
def test_akitav2_predict_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark akitav2-predict: 2 random 1.3 Mb sequences, human head (cold + warm)."""
    inputs = AkitaV2PredictInput(sequences=[_random_sequence(2), _random_sequence(3)])
    result = benchmark_twice(request, "akitav2-predict", lambda: run_akitav2_predict(inputs, AkitaV2PredictConfig()))
    validate_output(result)
    assert len(result.results) == 2
