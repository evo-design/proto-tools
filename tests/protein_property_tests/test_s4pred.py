"""Tests for the S4PRED secondary-structure tool."""

import csv
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    S4PREDPrediction,
    S4PREDSecondaryStructureConfig,
    S4PREDSecondaryStructureInput,
    S4PREDSecondaryStructureOutput,
    run_s4pred_secondary_structure,
)
from proto_tools.tools.protein_property.s4pred.s4pred_secondary_structure import _composition, example_input
from tests.conftest import benchmark_twice
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_SETUP_SH = (
    Path(__file__).resolve().parents[2] / "proto_tools/tools/protein_property/s4pred/standalone/setup.sh"
).read_text()


# ── Validation ────────────────────────────────────────────────────────────────


def test_s4pred_input_normalizes_single_sequence() -> None:
    """A bare string becomes a one-element list."""
    assert S4PREDSecondaryStructureInput(sequences="MKTAYIAK").sequences == ["MKTAYIAK"]  # type: ignore[arg-type]


def test_s4pred_input_accepts_non_canonical_codes() -> None:
    """X, B, Z, U and O are accepted and passed through as S4PRED's unknown token."""
    assert S4PREDSecondaryStructureInput(sequences=["MKXBZUOA"]).sequences == ["MKXBZUOA"]


def test_s4pred_input_rejects_lowercase_with_position() -> None:
    """Lowercase residues are rejected with the 1-indexed position of the first offender."""
    with pytest.raises(ValidationError, match=r"sequences\[0\]: invalid character\(s\) \['k'\] starting at position 2"):
        S4PREDSecondaryStructureInput(sequences=["MkTA"])


def test_s4pred_input_rejects_empty_sequence() -> None:
    """An empty sequence is rejected."""
    with pytest.raises(ValidationError, match=r"sequences\[1\]: cannot be empty"):
        S4PREDSecondaryStructureInput(sequences=["MKTA", ""])


def test_s4pred_composition_fractions_and_confidence() -> None:
    """State fractions count each state; mean confidence averages the per-residue max probability."""
    metrics = _composition("HHEC", [[0.1, 0.8, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7], [0.9, 0.05, 0.05]])
    assert metrics["helix_fraction"] == 0.5
    assert metrics["strand_fraction"] == 0.25
    assert metrics["coil_fraction"] == 0.25
    assert metrics["mean_confidence"] == pytest.approx((0.8 + 0.6 + 0.7 + 0.9) / 4)


def test_s4pred_setup_pins_commit_and_weights_checksum() -> None:
    """setup.sh checks out a fixed upstream commit and verifies the weights tarball by SHA-256."""
    assert re.search(r'S4PRED_COMMIT="[0-9a-f]{40}"', _SETUP_SH)
    assert re.search(r'S4PRED_WEIGHTS_SHA256="[0-9a-f]{64}"', _SETUP_SH)
    assert "proto_download_verified" in _SETUP_SH


# ── Export ────────────────────────────────────────────────────────────────────


def _toy_output() -> S4PREDSecondaryStructureOutput:
    probabilities = [[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]]
    return S4PREDSecondaryStructureOutput(
        predictions=[
            S4PREDPrediction(
                sequence="MK",
                secondary_structure="HC",
                probabilities=probabilities,
                **_composition("HC", probabilities),  # type: ignore[arg-type]
            )
        ]
    )


def test_export_csv(tmp_path: Path) -> None:
    """CSV export writes one 1-indexed row per residue with C/H/E probabilities."""
    _toy_output().export("s4pred", tmp_path, file_format="csv")
    with (tmp_path / "s4pred.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["position"] for row in rows] == ["1", "2"]
    assert rows[0]["state"] == "H"
    assert float(rows[0]["p_helix"]) == 0.8


def test_export_fasta(tmp_path: Path) -> None:
    """FASTA export follows S4PRED's fas layout: header, sequence, states."""
    _toy_output().export("s4pred", tmp_path, file_format="fasta")
    assert (tmp_path / "s4pred.fasta").read_text() == ">seq_0\nMK\nHC\n"


# ---------------------------------------------------------------------------
# Integration tests


def _check_example_predictions(result: object) -> None:
    assert isinstance(result, S4PREDSecondaryStructureOutput)
    inputs = example_input()
    assert result.success
    assert result.tool_id == "s4pred-secondary-structure"
    assert len(result) == len(inputs.sequences)
    for sequence, prediction in zip(inputs.sequences, result.predictions, strict=True):
        assert len(prediction.secondary_structure) == len(sequence)
        assert set(prediction.secondary_structure) <= {"C", "H", "E"}
        assert all(abs(sum(row) - 1.0) < 1e-4 for row in prediction.probabilities)
    ubiquitin, myoglobin = result.predictions
    # Myoglobin is an all-alpha globin; ubiquitin has a five-stranded beta sheet.
    assert myoglobin.get("helix_fraction") > 0.5
    assert myoglobin.get("strand_fraction") < 0.05
    assert ubiquitin.get("strand_fraction") > 0.15
    assert_metrics_in_spec(result)


@pytest.mark.uses_env
def test_s4pred_secondary_structure_cpu() -> None:
    """The example sequences run on CPU and give the expected fold classes."""
    result = run_s4pred_secondary_structure(example_input(), S4PREDSecondaryStructureConfig(device="cpu"))
    _check_example_predictions(result)


@pytest.mark.uses_gpu
def test_s4pred_secondary_structure_gpu() -> None:
    """The example sequences run with the default (cuda) config and give the expected fold classes."""
    _check_example_predictions(run_s4pred_secondary_structure(example_input()))


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("s4pred-secondary-structure")
@pytest.mark.slow
def test_s4pred_secondary_structure_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark s4pred-secondary-structure: 50 distinct ~150-residue sequences (cold + warm)."""
    myoglobin = example_input().sequences[1]
    # Rotating the sequence keeps every item distinct so the per-item cache never short-circuits.
    sequences = [myoglobin[i:] + myoglobin[:i] for i in range(50)]
    inputs = S4PREDSecondaryStructureInput(sequences=sequences)

    result = benchmark_twice(request, "s4pred", lambda: run_s4pred_secondary_structure(inputs))

    assert isinstance(result, S4PREDSecondaryStructureOutput)
    assert result.success
    assert len(result) == 50
    assert all(len(p.secondary_structure) == len(myoglobin) for p in result.predictions)
