"""Tests for the GRACE composite-element MPRA activity scoring tool."""

import csv
import json
import math
from pathlib import Path

import pytest

from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).parents[2] / "proto_tools/tools/sequence_scoring/grace/standalone"


def _load_grace_worker(monkeypatch):
    """Import the standalone worker from its real path; it only imports torch and grace when it loads models."""
    import importlib.util

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "proto_tools/utils/standalone_helpers_source"))
    spec = importlib.util.spec_from_file_location("_grace_test_worker", _STANDALONE / "inference.py")
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


# ── Validation ────────────────────────────────────────────────────────────────


def test_grace_input_normalizes_and_validates_sequences() -> None:
    """A single lowercase 30-mer becomes one uppercase item; other lengths and letters are rejected."""
    from proto_tools.tools.sequence_scoring.grace import GraceScoreInput

    assert GraceScoreInput(sequences="acgtn" * 6).sequences == ["ACGTN" * 6]
    with pytest.raises(ValueError, match="GRACE scores 30 bp elements; got a sequence of length 31"):
        GraceScoreInput(sequences=["A" * 31])
    with pytest.raises(ValueError, match="Invalid nucleotide characters in sequence: U"):
        GraceScoreInput(sequences="U" * 30)


def test_grace_config_checkpoint_and_cell_types() -> None:
    """The bundled release runs anywhere, a local directory only locally; cell types are de-duplicated."""
    from proto_tools.tools.sequence_scoring.grace import GraceScoreConfig

    assert GraceScoreConfig().remote_unsupported_reason("modal") is None
    reason = GraceScoreConfig(model_checkpoint="/data/my_grace").remote_unsupported_reason("modal")
    assert reason is not None and "local directory" in reason
    with pytest.raises(ValueError, match="model_checkpoint must not be empty"):
        GraceScoreConfig(model_checkpoint="")
    assert GraceScoreConfig(cell_types=["GM12878", "K562", "GM12878"]).cell_types == ["GM12878", "K562"]


def test_grace_bundle_matches_worker_and_setup(monkeypatch) -> None:
    """The bundled name and cell types agree between tool, worker and setup.sh, which fetches every model."""
    from proto_tools.tools.sequence_scoring.grace import GRACE_BUNDLED, GRACE_CELL_TYPES

    worker = _load_grace_worker(monkeypatch)
    assert set(worker._BUNDLED_CHECKPOINTS) == {GRACE_BUNDLED}
    assert worker.CELL_TYPES == GRACE_CELL_TYPES
    assert set(worker._BUNDLED_SCALING) == set(GRACE_CELL_TYPES)
    setup = (_STANDALONE / "setup.sh").read_text()
    assert f'GRACE_MODELS_DIR="${{WEIGHTS_DIR}}/{worker._BUNDLED_CHECKPOINTS[GRACE_BUNDLED]}"' in setup
    for cell in GRACE_CELL_TYPES:
        name = worker._CHECKPOINT_FILE.format(cell=cell)
        assert f'"${{GRACE_MODELS_URL}}/{name}" "${{GRACE_MODELS_DIR}}/{name}"' in setup


def test_grace_worker_reads_custom_activity_scaling(monkeypatch, tmp_path) -> None:
    """Bundled models use the built-in scaling; a custom directory must supply activity_scaling.json."""
    worker = _load_grace_worker(monkeypatch)
    assert worker.activity_scaling("fan2026", tmp_path) is worker._BUNDLED_SCALING
    with pytest.raises(FileNotFoundError, match=r"activity_scaling\.json is missing"):
        worker.activity_scaling(str(tmp_path), tmp_path)
    (tmp_path / "activity_scaling.json").write_text(json.dumps({"K562": {"mean": 0.5, "std": 2.0}}))
    assert worker.activity_scaling(str(tmp_path), tmp_path) == {"K562": {"mean": 0.5, "std": 2.0}}


def test_grace_run_dispatches_and_maps_scores(monkeypatch, tmp_path) -> None:
    """The run function sends the config, maps one score per cell, and exports."""
    import proto_tools.tools.sequence_scoring.grace.grace_score as grace_score
    from proto_tools.tools.sequence_scoring.grace import GraceScoreConfig, GraceScoreInput, run_grace_score

    payloads = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        payloads.append((toolkit, payload))
        return {"activity": {"GM12878": [0.5, -1.0], "K562": [1.25, 0.0]}}

    monkeypatch.setattr(grace_score.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    config = GraceScoreConfig(cell_types=["GM12878", "K562"], reverse_complement=False, device="cpu")
    result = run_grace_score(GraceScoreInput(sequences=["A" * 30, "C" * 30]), config)

    toolkit, payload = payloads[0]
    assert toolkit == "grace"
    assert (payload["cell_types"], payload["reverse_complement"]) == (["GM12878", "K562"], False)
    assert [dict(r.scores.items()) for r in result.results] == [
        {"GM12878": 0.5, "K562": 1.25},
        {"GM12878": -1.0, "K562": 0.0},
    ]
    assert_metrics_in_spec(result)

    result.export(name="grace", export_path=str(tmp_path), file_format="csv")
    rows = list(csv.DictReader((tmp_path / "grace.csv").open()))
    assert [(row["sequence_index"], row["GM12878"], row["K562"]) for row in rows] == [
        ("0", "0.5", "1.25"),
        ("1", "-1.0", "0.0"),
    ]
    result.export(name="grace", export_path=str(tmp_path), file_format="json")
    assert json.loads((tmp_path / "grace.json").read_text())["results"][1]["scores"]["K562"] == 0.0


# ---------------------------------------------------------------------------
# Integration tests

# The test-split composite element Gabpa:Elk1:Elk3.W.Hivep2_-4|+|+ of the Fan et al. 2026 library with its
# left, right and double motif mutants, a test-split single motif (Zkscan3), and the original with two
# bases set to N. Expected values are upstream GRACE's own inference at commit 3e44cd75 (GraceDataModule
# scaler, load_model of the training checkpoint into TFMPRAModel, GracePredictor.predict_from_seqs with
# 50 bp adapter flanks, then pred * scaler_std + scaler_mean) on CPU in float32; see llm_biology_evals
# analyses/grace_reference.
_REFERENCE_ELEMENTS: list[str] = [
    "CGGGGACTCGGTAACCGGAAGTCATCCGAA",
    "CGGGGACTCGGGCACCGGAAGTCATCCGAA",
    "CGGGGACTCGGTAACCGGCCGTCATCCGAA",
    "CGGGGACTCGGGCACCGGCCGTCATCCGAA",
    "GGCCGAAGTTGAGGCTAGCCCCAGCATACC",
    "CGGGGACTCGNNAACCGGAAGTCATCCGAA",
]
_REFERENCE_RC_AVERAGE: dict[str, list[float]] = {
    "K562": [1.221814, 0.596893, -0.065533, -0.170311, -0.251808, 1.109967],
    "GM12878": [0.794619, 0.777639, -0.050878, -0.068566, -0.182731, 0.717169],
}
_REFERENCE_FORWARD: dict[str, list[float]] = {
    "K562": [1.395153, 0.600700, -0.010694, -0.100534, -0.159647, 1.372931],
    "GM12878": [0.835159, 0.846088, -0.032134, -0.037805, -0.187083, 0.971193],
}


@pytest.mark.uses_env
def test_grace_matches_upstream_predictor() -> None:
    """The default config (strand average) and the forward strand alone reproduce upstream GRACE."""
    from proto_tools.tools.sequence_scoring.grace import GraceScoreConfig, GraceScoreInput, run_grace_score

    inputs = GraceScoreInput(sequences=_REFERENCE_ELEMENTS)
    default = run_grace_score(inputs, GraceScoreConfig(device="cpu"))
    assert default.success, default.errors
    assert default.tool_id == "grace-score"
    for cell, expected in _REFERENCE_RC_AVERAGE.items():
        assert [r.scores[cell] for r in default.results] == pytest.approx(expected, abs=1e-5)
    assert_metrics_in_spec(default)

    forward = run_grace_score(inputs, GraceScoreConfig(device="cpu", reverse_complement=False))
    assert forward.success, forward.errors
    for cell, expected in _REFERENCE_FORWARD.items():
        assert [r.scores[cell] for r in forward.results] == pytest.approx(expected, abs=1e-5)


@pytest.mark.benchmark("grace-score")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_grace_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark grace-score on 5000 random 30 bp elements, both cell types (cold + warm)."""
    from proto_tools.tools.sequence_scoring.grace import GraceScoreConfig, GraceScoreInput, run_grace_score

    inputs = GraceScoreInput(sequences=random_dna_sequences(n=5000, length=30, seed=0))
    config = GraceScoreConfig()

    result = benchmark_twice(request, "grace", lambda: run_grace_score(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert result.tool_id == "grace-score"
    assert len(result.results) == 5000
    assert all(math.isfinite(r.scores[cell]) for r in result.results for cell in result.cell_types)
