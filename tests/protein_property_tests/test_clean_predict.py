"""Tests for CLEAN EC number prediction."""

import ast
import csv
from pathlib import Path
from typing import get_args

import pytest

from proto_tools.tools import (
    CLEANPredictConfig,
    CLEANPredictInput,
    CLEANPrediction,
    CLEANPredictOutput,
    ECCandidate,
    run_clean_predict,
)
from proto_tools.tools.protein_property.clean.clean_predict import example_input
from tests.conftest import benchmark_twice, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/protein_property/clean/standalone"

# EC labels of the example sequences in CLEAN's New-392 benchmark (UniProt E0VIU9 and B1VB82), which
# upstream CLEAN calls correctly with high confidence.
_EXAMPLE_ECS = ["2.3.2.31", "2.7.1.177"]


def _prediction(sequence: str, ecs: list[tuple[str, float, float]], called: int) -> CLEANPrediction:
    candidates = [ECCandidate(ec_number=ec, distance=d, confidence=c) for ec, d, c in ecs]
    return CLEANPrediction(
        sequence=sequence,
        predicted_ecs=candidates[:called],
        nearest_ecs=candidates,
        top_ec_distance=candidates[0].distance,
        top_ec_confidence=candidates[0].confidence,
        num_predicted_ecs=called,
    )


# ── Validation ────────────────────────────────────────────────────────────────


def test_clean_predict_input_normalizes_single_string():
    """A bare string is wrapped to a one-item list."""
    assert CLEANPredictInput(sequences="MKTAYIAK").sequences == ["MKTAYIAK"]


def test_clean_predict_input_rejects_non_esm_characters():
    """Lowercase and non-amino-acid characters are rejected with the offending index."""
    with pytest.raises(ValueError, match=r"sequences\[1\]: invalid character"):
        CLEANPredictInput(sequences=["MKTAYIAK", "MKT*AYI"])
    with pytest.raises(ValueError, match="invalid character"):
        CLEANPredictInput(sequences=["mktayiak"])


def test_clean_predict_input_rejects_empty_sequence():
    """An empty sequence has no ESM-1b embedding."""
    with pytest.raises(ValueError, match=r"sequences\[0\]: cannot be empty"):
        CLEANPredictInput(sequences=[""])


def test_clean_predict_input_accepts_ambiguity_codes():
    """X, B, Z, U and O are ESM-1b tokens, so they pass through."""
    assert CLEANPredictInput(sequences=["MKXBZUOA"]).sequences == ["MKXBZUOA"]


def test_clean_checkpoints_match_standalone():
    """Every checkpoint the config accepts has upstream files mapped in the worker."""
    tree = ast.parse((_STANDALONE / "inference.py").read_text())
    mapping = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CHECKPOINT_FILES" for t in node.targets)
    )
    assert isinstance(mapping, ast.Dict)
    worker_checkpoints = {ast.literal_eval(key) for key in mapping.keys if key is not None}
    config_checkpoints = set(get_args(CLEANPredictConfig.model_fields["model_checkpoint"].annotation))
    assert worker_checkpoints == config_checkpoints


def test_clean_setup_fetches_pinned_assets():
    """setup.sh pins the upstream commit and verifies every downloaded archive."""
    setup = (_STANDALONE / "setup.sh").read_text()
    assert 'CLEAN_COMMIT="f2bf2a4f497fa2cc87dac2a1bb314fee587c0a15"' in setup
    assert "1kwYd4VtzYuMvJMWXy6Vks91DSUAOcKpZ" in setup
    assert setup.count("proto_download_verified") == 2


def test_export_csv(tmp_path):
    """CSV export writes one row per called EC, ranked within each sequence."""
    output = CLEANPredictOutput(
        predictions=[
            _prediction("MKTAYIAK", [("1.1.1.1", 0.5, 0.99), ("1.1.1.2", 4.0, 0.01)], called=1),
            _prediction("MKTAYIAR", [("2.7.11.1", 1.0, 0.9), ("2.7.11.22", 1.1, 0.8)], called=2),
        ]
    )
    output.export("clean", tmp_path, file_format="csv")
    with (tmp_path / "clean.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["sequence_index"], r["rank"], r["ec_number"]) for r in rows] == [
        ("0", "1", "1.1.1.1"),
        ("1", "1", "2.7.11.1"),
        ("1", "2", "2.7.11.22"),
    ]


def test_clean_prediction_top_ec():
    """top_ec is the nearest called EC."""
    prediction = _prediction("MKTAYIAK", [("3.1.1.1", 0.2, 0.99), ("3.1.1.2", 3.0, 0.1)], called=1)
    assert prediction.top_ec == "3.1.1.1"


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_gpu
def test_clean_predict_example_recovers_labels():
    """Max-separation calling recovers the benchmark EC of both example enzymes."""
    result = run_clean_predict(example_input(), CLEANPredictConfig())

    validate_output(result)
    assert_metrics_in_spec(result)
    assert result.tool_id == "clean-predict"
    assert [p.top_ec for p in result.predictions] == _EXAMPLE_ECS
    for prediction in result.predictions:
        distances = [c.distance for c in prediction.nearest_ecs]
        assert len(distances) == 10
        assert distances == sorted(distances)
        assert prediction.predicted_ecs == prediction.nearest_ecs[: prediction.num_predicted_ecs]
        assert all(0.0 <= c.confidence <= 1.0 for c in prediction.nearest_ecs)


@pytest.mark.uses_gpu
def test_clean_predict_p_value_calling():
    """P-value calling keeps the same nearest EC and calls more ECs as the threshold loosens."""
    inputs = example_input()
    strict = run_clean_predict(inputs, CLEANPredictConfig(ec_calling="p_value", p_value=1e-5))
    loose = run_clean_predict(inputs, CLEANPredictConfig(ec_calling="p_value", p_value=1e-1))

    validate_output(strict)
    assert [p.top_ec for p in strict.predictions] == _EXAMPLE_ECS
    for tight, wide in zip(strict.predictions, loose.predictions, strict=True):
        assert tight.nearest_ecs == wide.nearest_ecs
        assert 1 <= tight.num_predicted_ecs <= wide.num_predicted_ecs
    assert sum(p.num_predicted_ecs for p in loose.predictions) > sum(p.num_predicted_ecs for p in strict.predictions)


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("clean-predict")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_clean_predict_benchmark(request: pytest.FixtureRequest):
    """Benchmark EC prediction on a batch of 64 enzyme-length sequences (cold + warm)."""
    sequences = random_protein_sequences(64, 400, seed=0)

    result = benchmark_twice(
        request,
        "clean",
        lambda: run_clean_predict(CLEANPredictInput(sequences=sequences), CLEANPredictConfig()),
    )

    assert result.tool_id == "clean-predict"
    assert len(result.predictions) == len(sequences)
    assert all(len(prediction.nearest_ecs) == 10 for prediction in result.predictions)
