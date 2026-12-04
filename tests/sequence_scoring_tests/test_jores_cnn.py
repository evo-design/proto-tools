"""Tests for the Jores 2021 plant promoter CNN (EUGENe) scoring tool."""

import csv
import json
import math
from pathlib import Path

import pytest

from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).parents[2] / "proto_tools/tools/sequence_scoring/jores_cnn/standalone"


def _load_jores_cnn_worker(monkeypatch):
    """Import the standalone worker from its real path; it only imports torch when it scores."""
    import importlib.util

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "proto_tools/utils/standalone_helpers_source"))
    spec = importlib.util.spec_from_file_location("_jores_cnn_test_worker", _STANDALONE / "inference.py")
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


# ── Validation ────────────────────────────────────────────────────────────────


def test_jores_cnn_input_normalizes_and_validates_promoters() -> None:
    """A single lowercase promoter becomes one uppercase item; length and alphabet are enforced."""
    from proto_tools.tools.sequence_scoring.jores_cnn import JoresCNNScoreInput

    inputs = JoresCNNScoreInput(sequences="acgtn" * 34)
    assert inputs.sequences == ["ACGTN" * 34]
    with pytest.raises(ValueError, match="exactly 170 bp; got 169"):
        JoresCNNScoreInput(sequences="A" * 169)
    with pytest.raises(ValueError, match="Invalid nucleotide characters in sequence: U"):
        JoresCNNScoreInput(sequences="U" * 170)


def test_jores_cnn_bundled_checkpoints_match_config_and_setup(monkeypatch) -> None:
    """Every bundled checkpoint name has a worker entry, and setup.sh fetches and pins each file."""
    from proto_tools.tools.sequence_scoring.jores_cnn import JORES_CNN_SYSTEMS

    worker = _load_jores_cnn_worker(monkeypatch)
    assert set(worker._BUNDLED_CHECKPOINTS) == set(JORES_CNN_SYSTEMS)
    setup = (_STANDALONE / "setup.sh").read_text()
    for filename in worker._BUNDLED_CHECKPOINTS.values():
        assert setup.count(f'["{filename}"]=') == 2, f"setup.sh does not extract and checksum {filename}"


def test_jores_cnn_config_rejects_local_checkpoint_on_remote() -> None:
    """Bundled names run anywhere; a custom checkpoint path only runs locally; empty is rejected."""
    from proto_tools.tools.sequence_scoring.jores_cnn import JoresCNNScoreConfig

    assert JoresCNNScoreConfig(model_checkpoint="combined").remote_unsupported_reason("modal") is None
    reason = JoresCNNScoreConfig(model_checkpoint="/data/my_jores.ckpt").remote_unsupported_reason("modal")
    assert reason is not None and "local file" in reason
    with pytest.raises(ValueError, match="model_checkpoint must not be empty"):
        JoresCNNScoreConfig(model_checkpoint="")


def test_jores_cnn_run_dispatches_and_maps_scores(monkeypatch, tmp_path) -> None:
    """run_jores_cnn_score sends the checkpoint name and maps one enrichment per sequence."""
    import proto_tools.tools.sequence_scoring.jores_cnn.jores_cnn_score as jores_cnn_score
    from proto_tools.tools.sequence_scoring.jores_cnn import (
        JoresCNNScoreConfig,
        JoresCNNScoreInput,
        run_jores_cnn_score,
    )

    payloads = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        payloads.append((toolkit, payload))
        return {"enrichment": [1.25, -0.5]}

    monkeypatch.setattr(jores_cnn_score.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    result = run_jores_cnn_score(
        JoresCNNScoreInput(sequences=["A" * 170, "C" * 170]),
        JoresCNNScoreConfig(model_checkpoint="proto", device="cpu", num_dropout_passes=4, seed=3),
    )

    toolkit, payload = payloads[0]
    assert toolkit == "jores_cnn"
    assert payload["model_checkpoint"] == "proto"
    assert (payload["num_dropout_passes"], payload["seed"]) == (4, 3)
    assert [r.scores["enrichment"] for r in result.results] == [1.25, -0.5]
    assert result.system == "maize protoplast"
    assert_metrics_in_spec(result)

    result.export(name="jores", export_path=str(tmp_path), file_format="csv")
    rows = list(csv.DictReader((tmp_path / "jores.csv").open()))
    assert [(row["sequence_index"], row["enrichment"]) for row in rows] == [("0", "1.25"), ("1", "-0.5")]
    result.export(name="jores", export_path=str(tmp_path), file_format="json")
    assert json.loads((tmp_path / "jores.json").read_text())["results"][1]["enrichment"] == -0.5


# ---------------------------------------------------------------------------
# Integration tests

# The first three promoters of the leaf test set in EUGENe's jores21 benchmark (Zenodo 7140083), and
# each bundled checkpoint's predictions for them from upstream eugene-tools 0.0.4 on CPU (torch 1.11). Upstream
# Jores21CNN keeps BiConv1D dropout on at inference, so proto/combined are one pass after
# ``torch.manual_seed(42)``; the leaf Hybrid is deterministic and also equals the zip's published predictions.
_REFERENCE_PROMOTERS: list[str] = [
    (
        "TGAGTGAAGGCAGAATTGACCCATGCAGCTTCCTTTCTTTCACCACTCACTTGCTAGGAAACTACAAAAATAGAAAAAGAAAACT"
        "CACGGCAACCAAAAACGCGAACTCCTAGAGGGTTTCGAACACTTTGAAATTTGTATCAGACATCAAATGAAATCTTTAACTTCTT"
    ),
    (
        "GTATATATATAGGCGAGGAGAGTTAAGGCCAAGGGAGCCATGGATAGCTAGGCGAGGAGGGAGAAGAAGAGAAGCAAACAGAGCA"
        "AAGAACAATGGCAAGCAGAGCAGAGGATGGTGCCATGAGCCGCATGTCCTTGTGTGAACACAGAAGAGGGCGAGAATCACAGTGC"
    ),
    (
        "CTAAGCAGAGGAGCTAGCTAGGAAGAGGTACGGTGCTGGCTAAGCTAGCTAGATCCATCGTCCATGGAACTGAGAGCAGCAGCTA"
        "CCTATATATCTAGCTGGTTTTCTAACGACGATGACGACGACCGCGGGACTAGCATGATGCAGCTAGCTGAACACAGTTGTAGGCA"
    ),
]
_REFERENCE_ENRICHMENT: dict[str, list[float]] = {
    "leaf": [0.182254, 3.407218, 0.162724],
    "proto": [-0.972964, 1.456296, 0.798677],
    "combined": [-0.117999, 2.256694, 1.190208],
}


@pytest.mark.uses_env
@pytest.mark.parametrize("checkpoint", ["leaf", "proto", "combined"])
def test_jores_cnn_matches_upstream_eugene(checkpoint: str) -> None:
    """Each bundled checkpoint reproduces upstream EUGENe's seeded predictions on real test-set promoters."""
    from proto_tools.tools.sequence_scoring.jores_cnn import (
        JoresCNNScoreConfig,
        JoresCNNScoreInput,
        run_jores_cnn_score,
    )

    result = run_jores_cnn_score(
        JoresCNNScoreInput(sequences=_REFERENCE_PROMOTERS),
        JoresCNNScoreConfig(model_checkpoint=checkpoint, device="cpu", seed=42),
    )
    assert result.success, result.errors
    assert result.tool_id == "jores_cnn-score"
    predicted = [r.scores["enrichment"] for r in result.results]
    assert predicted == pytest.approx(_REFERENCE_ENRICHMENT[checkpoint], abs=1e-4)
    assert_metrics_in_spec(result)


@pytest.mark.uses_env
def test_jores_cnn_example_input_averages_dropout_passes() -> None:
    """The example promoter scores as strong in leaf; averaging passes moves proto toward its mean and is seeded."""
    from proto_tools.tools.sequence_scoring.jores_cnn import JoresCNNScoreConfig, run_jores_cnn_score
    from proto_tools.tools.sequence_scoring.jores_cnn.jores_cnn_score import example_input

    leaf = run_jores_cnn_score(example_input(), JoresCNNScoreConfig(device="cpu"))
    assert leaf.success, leaf.errors
    assert leaf.results[0].scores["enrichment"] > 2.0  # measured leaf log2 enrichment 5.15

    def proto(seed: int, passes: int) -> float:
        config = JoresCNNScoreConfig(model_checkpoint="proto", device="cpu", seed=seed, num_dropout_passes=passes)
        result = run_jores_cnn_score(example_input(), config)
        assert result.success, result.errors
        return float(result.results[0].scores["enrichment"])

    assert proto(1, 1) != proto(2, 1)
    averaged = [proto(seed, 64) for seed in (1, 2)]
    assert averaged[0] != averaged[1]
    assert abs(averaged[0] - averaged[1]) < 0.2


@pytest.mark.benchmark("jores_cnn-score")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_jores_cnn_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark jores_cnn-score on 25000 promoters of length 170 with the proto Jores21CNN (cold + warm)."""
    from proto_tools.tools.sequence_scoring.jores_cnn import (
        JoresCNNScoreConfig,
        JoresCNNScoreInput,
        run_jores_cnn_score,
    )

    inputs = JoresCNNScoreInput(sequences=random_dna_sequences(n=25000, length=170, seed=0))
    config = JoresCNNScoreConfig(model_checkpoint="proto", seed=0)

    result = benchmark_twice(request, "jores_cnn", lambda: run_jores_cnn_score(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert result.tool_id == "jores_cnn-score"
    assert len(result.results) == 25000
    assert all(math.isfinite(r.scores["enrichment"]) for r in result.results)
