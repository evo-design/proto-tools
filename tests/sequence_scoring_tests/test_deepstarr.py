"""Tests for the DeepSTARR and DeepSTARR-embryo scoring tools."""

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    DeepSTARREmbryoScoreConfig,
    DeepSTARREmbryoScoreInput,
    DeepSTARRScoreConfig,
    DeepSTARRScoreInput,
    run_deepstarr_embryo_score,
    run_deepstarr_score,
)
from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_ROOT = Path(__file__).parents[2]
_STANDALONE = _ROOT / "proto_tools/tools/sequence_scoring/deepstarr/standalone"


def _load_worker(monkeypatch):
    """Import the standalone worker from its real path; only numpy is needed outside of scoring."""
    import importlib.util

    monkeypatch.syspath_prepend(str(_ROOT / "proto_tools/utils/standalone_helpers_source"))
    spec = importlib.util.spec_from_file_location("_deepstarr_test_worker", _STANDALONE / "inference.py")
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


# ── Validation ────────────────────────────────────────────────────────────────


def test_deepstarr_input_normalizes_and_validates_dna() -> None:
    """A single lower-case string becomes one upper-case sequence; N is allowed, U and X are not."""
    assert DeepSTARRScoreInput(sequences="acgtn").sequences == ["ACGTN"]
    with pytest.raises(ValidationError, match="Invalid nucleotide characters in sequence: U"):
        DeepSTARRScoreInput(sequences=["ACGU"])
    with pytest.raises(ValidationError, match="Sequence cannot be empty"):
        DeepSTARRScoreInput(sequences=["  "])


def test_deepstarr_run_rejects_wrong_length_for_bundled_models() -> None:
    """The bundled models are fixed-length (249 and 1,001 bp), checked before dispatch."""
    with pytest.raises(ValueError, match="needs 249 bp sequences; sequence 0 has 248 bp"):
        run_deepstarr_score(DeepSTARRScoreInput(sequences=["A" * 248]), DeepSTARRScoreConfig())
    with pytest.raises(ValueError, match="needs 1001 bp sequences; sequence 1 has 249 bp"):
        run_deepstarr_embryo_score(
            DeepSTARREmbryoScoreInput(sequences=["A" * 1001, "A" * 249]), DeepSTARREmbryoScoreConfig()
        )


def test_deepstarr_embryo_config_validates_tissues_against_the_checkpoint() -> None:
    """Bundled ensembles accept only their own tissues; a custom directory is checked by the worker."""
    assert DeepSTARREmbryoScoreConfig(tissues="Gut").tissues == ["Gut"]
    with pytest.raises(ValidationError, match=r"'enhancer_activity' has no models for \['midgut'\]"):
        DeepSTARREmbryoScoreConfig(tissues=["midgut"])
    assert DeepSTARREmbryoScoreConfig(model_checkpoint="accessibility", tissues=["midgut"]).tissues == ["midgut"]
    assert DeepSTARREmbryoScoreConfig(model_checkpoint="/my/models", tissues=["wing"]).tissues == ["wing"]
    with pytest.raises(ValidationError, match="tissues must be unique"):
        DeepSTARREmbryoScoreConfig(tissues=["Gut", "Gut"])
    with pytest.raises(ValidationError, match="tissues cannot be empty"):
        DeepSTARREmbryoScoreConfig(tissues=[])


def test_deepstarr_remote_runs_bundled_models_but_not_local_paths() -> None:
    """Bundled names are provisioned remotely; a local model path is not."""
    assert DeepSTARRScoreConfig().remote_unsupported_reason("modal") is None
    assert DeepSTARREmbryoScoreConfig(model_checkpoint="accessibility").remote_unsupported_reason("modal") is None
    reason = DeepSTARRScoreConfig(model_checkpoint="/my/DeepSTARR.model").remote_unsupported_reason("modal")
    assert reason is not None and "local path" in reason
    assert DeepSTARREmbryoScoreConfig(model_checkpoint="/my/models").remote_unsupported_reason("modal") is not None


def test_deepstarr_run_dispatches_and_maps_scores(monkeypatch) -> None:
    """Both tools send the checkpoint to the worker and map its rows back in input order."""
    import proto_tools.tools.sequence_scoring.deepstarr.deepstarr_embryo_score as embryo_module
    import proto_tools.tools.sequence_scoring.deepstarr.deepstarr_score as s2_module

    payloads = []

    def fake_s2(toolkit, payload, *, instance=None, config=None):
        payloads.append((toolkit, payload))
        return {"scores": [{"Dev": 1.5, "Hk": -0.5}, {"Dev": 0.25, "Hk": 2.0}]}

    monkeypatch.setattr(s2_module.ToolInstance, "dispatch", staticmethod(fake_s2))
    result = run_deepstarr_score(DeepSTARRScoreInput(sequences=["A" * 249, "C" * 249]), DeepSTARRScoreConfig())
    assert payloads[0][0] == "deepstarr"
    assert payloads[0][1]["operation"] == "score_s2"
    assert payloads[0][1]["model_checkpoint"] == "deepstarr"
    assert [dict(r.scores.items()) for r in result.results] == [{"Dev": 1.5, "Hk": -0.5}, {"Dev": 0.25, "Hk": 2.0}]
    assert_metrics_in_spec(result)

    def fake_embryo(toolkit, payload, *, instance=None, config=None):
        payloads.append((toolkit, payload))
        return {
            "tissues": ["Gut", "muscle"],
            "models_per_tissue": {"Gut": 29, "muscle": 29},
            "scores": [{"Gut": 0.9, "muscle": 0.1}],
        }

    monkeypatch.setattr(embryo_module.ToolInstance, "dispatch", staticmethod(fake_embryo))
    out = run_deepstarr_embryo_score(
        DeepSTARREmbryoScoreInput(sequences=["G" * 1001]), DeepSTARREmbryoScoreConfig(tissues=["Gut", "muscle"])
    )
    assert payloads[1][1]["operation"] == "score_embryo"
    assert payloads[1][1]["tissues"] == ["Gut", "muscle"]
    assert out.tissues == ["Gut", "muscle"]
    assert out.models_per_tissue == {"Gut": 29, "muscle": 29}
    assert out.results[0].scores["Gut"] == 0.9
    assert_metrics_in_spec(out)

    # With no tissues requested, a bundled ensemble asks for all of its tissues in the paper's order
    run_deepstarr_embryo_score(DeepSTARREmbryoScoreInput(sequences=["G" * 1001]), DeepSTARREmbryoScoreConfig())
    assert payloads[2][1]["tissues"] == ["brain_VNC", "muscle", "epidermis", "Gut", "brain_spec"]


# ── Worker ────────────────────────────────────────────────────────────────────


def test_deepstarr_bundled_checkpoints_match_the_configs_and_setup(monkeypatch) -> None:
    """The worker's bundled names are the configs' names, and setup.sh downloads every one."""
    from proto_tools.tools.sequence_scoring.deepstarr.deepstarr_embryo_score import EMBRYO_BUNDLED_MODELS
    from proto_tools.tools.sequence_scoring.deepstarr.deepstarr_score import DEEPSTARR_BUNDLED_MODELS

    worker = _load_worker(monkeypatch)
    assert set(worker._BUNDLED_CHECKPOINTS) == DEEPSTARR_BUNDLED_MODELS | EMBRYO_BUNDLED_MODELS
    setup = (_STANDALONE / "setup.sh").read_text()
    prefix = worker._BUNDLED_CHECKPOINTS["deepstarr"]
    for suffix in (".json", ".h5"):
        assert f'"${{WEIGHTS_DIR}}/{prefix}{suffix}"' in setup, f"setup.sh does not download {prefix}{suffix}"
    for name in EMBRYO_BUNDLED_MODELS:
        archive = worker._BUNDLED_CHECKPOINTS[name]
        assert f"_deepstarr_fetch_ensemble {archive} " in setup, f"setup.sh does not download {archive}"


def test_deepstarr_worker_one_hot_matches_upstream_encoding(monkeypatch) -> None:
    """A, C, G, T map to columns 0-3 and N to an all-zero row, as upstream's SequenceHelper does."""
    worker = _load_worker(monkeypatch)
    encoded = worker.one_hot(["ACGTN"])
    assert encoded.shape == (1, 5, 4)
    assert encoded[0].tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    with pytest.raises(ValueError, match="must share one length"):
        worker.one_hot(["ACGT", "ACG"])


def test_deepstarr_worker_groups_embryo_models_by_tissue(monkeypatch, tmp_path) -> None:
    """Zenodo-layout folders group by tissue, with the accessibility _DeepSTARR2 suffix dropped."""
    worker = _load_worker(monkeypatch)
    for name in (
        "Results_fold01_brain_spec_rep1",
        "Results_fold02_brain_spec_rep1",
        "Results_fold01_CNS_DeepSTARR2_rep3",
    ):
        (tmp_path / name).mkdir()
        (tmp_path / name / "Model.json").write_text("{}")
    (tmp_path / "notes").mkdir()
    grouped = worker.embryo_models(str(tmp_path))
    assert sorted(grouped) == ["CNS", "brain_spec"]
    assert [Path(p).parent.name for p in grouped["brain_spec"]] == [
        "Results_fold01_brain_spec_rep1",
        "Results_fold02_brain_spec_rep1",
    ]
    with pytest.raises(FileNotFoundError, match="no Results_fold"):
        worker.embryo_models(str(tmp_path / "notes"))


# ---------------------------------------------------------------------------
# Integration tests

# Upstream predictions for each tool's example_input(), from upstream's own scripts under its
# documented environment (Python 3.7, TensorFlow 1.14, Keras 2.2.4); see the toolkit README.
# Embryo values are the mean over a tissue's models with finite weights (the ones upstream doesn't
# predict NaN with); measured differences were <= 1e-4 on outputs up to ~30 in magnitude.
_UPSTREAM_TOLERANCE = 1e-4
_UPSTREAM_S2_EXAMPLE = {"Dev": 5.8252296, "Hk": 3.1800914}
_UPSTREAM_EMBRYO_EXAMPLE = {
    "enhancer_activity": {
        "brain_VNC": 0.92162687,
        "muscle": 0.67951976,
        "epidermis": 0.61671659,
        "Gut": 0.56375718,
        "brain_spec": 0.30713933,
    },
    "accessibility": {"CNS": 17.73177, "midgut": -2.9898157},
}


@pytest.mark.uses_env
def test_deepstarr_score_example_matches_upstream() -> None:
    """The bundled model reproduces upstream's DeepSTARR_pred_new_sequence.py on the example enhancer."""
    from proto_tools.tools.sequence_scoring.deepstarr.deepstarr_score import example_input

    result = run_deepstarr_score(example_input(), DeepSTARRScoreConfig())
    assert result.success and result.tool_id == "deepstarr-score"
    scores = result.results[0].scores
    assert scores["Dev"] == pytest.approx(_UPSTREAM_S2_EXAMPLE["Dev"], abs=_UPSTREAM_TOLERANCE)
    assert scores["Hk"] == pytest.approx(_UPSTREAM_S2_EXAMPLE["Hk"], abs=_UPSTREAM_TOLERANCE)
    assert_metrics_in_spec(result)
    validate_output(result)


@pytest.mark.uses_env
def test_deepstarr_embryo_score_example_matches_upstream() -> None:
    """Both bundled ensembles reproduce upstream's fold-averaged predictions on the example tile."""
    from proto_tools.tools.sequence_scoring.deepstarr.deepstarr_embryo_score import example_input

    activity = run_deepstarr_embryo_score(example_input(), DeepSTARREmbryoScoreConfig())
    assert activity.success and activity.tool_id == "deepstarr-embryo-score"
    assert activity.tissues == ["brain_VNC", "muscle", "epidermis", "Gut", "brain_spec"]
    # Models with NaN weights in the published archive are left out of each tissue's mean
    assert activity.models_per_tissue == {"brain_VNC": 22, "muscle": 28, "epidermis": 23, "Gut": 23, "brain_spec": 27}
    for tissue, expected in _UPSTREAM_EMBRYO_EXAMPLE["enhancer_activity"].items():
        assert activity.results[0].scores[tissue] == pytest.approx(expected, abs=_UPSTREAM_TOLERANCE), tissue
    assert_metrics_in_spec(activity)
    validate_output(activity)

    accessibility = run_deepstarr_embryo_score(
        example_input(), DeepSTARREmbryoScoreConfig(model_checkpoint="accessibility", tissues=["CNS", "midgut"])
    )
    assert accessibility.tissues == ["CNS", "midgut"]
    for tissue in ("CNS", "midgut"):
        expected = _UPSTREAM_EMBRYO_EXAMPLE["accessibility"][tissue]
        assert accessibility.results[0].scores[tissue] == pytest.approx(expected, abs=10 * _UPSTREAM_TOLERANCE), tissue
        assert math.isfinite(accessibility.results[0].scores[tissue])


# ---------------------------------------------------------------------------
# Benchmarks


@pytest.mark.benchmark("deepstarr-score")
@pytest.mark.slow
@pytest.mark.uses_env
def test_deepstarr_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark deepstarr-score on 10000 random 249 bp sequences (cold + warm)."""
    inputs = DeepSTARRScoreInput(sequences=random_dna_sequences(n=10000, length=249, seed=0))
    config = DeepSTARRScoreConfig(batch_size=256)
    result = benchmark_twice(request, "deepstarr", lambda: run_deepstarr_score(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert len(result.results) == 10000
    assert all(math.isfinite(r.scores["Dev"]) and math.isfinite(r.scores["Hk"]) for r in result.results)


@pytest.mark.benchmark("deepstarr-embryo-score")
@pytest.mark.slow
@pytest.mark.uses_env
def test_deepstarr_embryo_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark deepstarr-embryo-score on 500 random 1,001 bp sequences, all enhancer tissues (cold + warm)."""
    inputs = DeepSTARREmbryoScoreInput(sequences=random_dna_sequences(n=500, length=1001, seed=0))
    config = DeepSTARREmbryoScoreConfig(batch_size=128)
    result = benchmark_twice(request, "deepstarr", lambda: run_deepstarr_embryo_score(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert len(result.results) == 500
    assert all(0.0 <= v <= 1.0 for r in result.results for v in r.scores.values())
