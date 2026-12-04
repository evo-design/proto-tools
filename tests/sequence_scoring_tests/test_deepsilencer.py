"""Tests for DeepSilencer silencer scoring."""

import ast
import json
import random
from pathlib import Path

import pytest

import proto_tools.tools.sequence_scoring.deepsilencer.deepsilencer_score as module
from proto_tools.tools.sequence_scoring.deepsilencer import (
    DEEPSILENCER_BUNDLED_MODELS,
    DeepSilencerScoreConfig,
    DeepSilencerScoreInput,
    run_deepsilencer_score,
)
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(module.__file__).resolve().parent / "standalone"
_SILENCER = module._EXAMPLE_SILENCER
_NON_SILENCER = module._EXAMPLE_NON_SILENCER

# Upstream DeepSilencer (code/DeepSilencer.py, keras 2.3.1 on tensorflow 1.15.5) on the two example
# sequences, as (probability, logit). The logit is the final dense layer before its sigmoid.
_UPSTREAM_REFERENCE = {
    "kmer_seq": [(0.9381529688835144, 2.7192492485046387), (0.000524669885635376, -7.552282333374023)],
    "kmer_seq_self_projection": [(0.9838888049125671, 4.112000465393066), (0.009929865598678589, -4.602224349975586)],
}


def _bundled_checkpoints() -> dict[str, str]:
    """Read ``_BUNDLED_CHECKPOINTS`` from run.py without importing its environment-only modules."""
    tree = ast.parse((_STANDALONE / "run.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "_BUNDLED_CHECKPOINTS":
            return ast.literal_eval(node.value)  # type: ignore[arg-type]
    raise AssertionError("_BUNDLED_CHECKPOINTS not found in run.py")


# ── Validation ────────────────────────────────────────────────────────────────


def test_input_uppercases_and_wraps_a_single_sequence() -> None:
    assert DeepSilencerScoreInput(sequences=_SILENCER.lower()).sequences == [_SILENCER]


def test_input_rejects_wrong_length_instead_of_padding() -> None:
    with pytest.raises(ValueError, match="exactly 200 bp; got 199"):
        DeepSilencerScoreInput(sequences=[_SILENCER[:-1]])
    with pytest.raises(ValueError, match="exactly 200 bp; got 201"):
        DeepSilencerScoreInput(sequences=[_SILENCER + "A"])


def test_input_rejects_non_acgt() -> None:
    with pytest.raises(ValueError, match=r"other than A, C, G, T: \['N'\]"):
        DeepSilencerScoreInput(sequences=["N" + _SILENCER[1:]])


def test_local_checkpoint_is_unavailable_remotely() -> None:
    assert DeepSilencerScoreConfig().remote_unsupported_reason("modal") is None
    reason = DeepSilencerScoreConfig(model_checkpoint="/data/my_weights.h5").remote_unsupported_reason("modal")
    assert reason is not None and "local file" in reason


def test_bundled_checkpoints_match_host_and_are_downloaded_by_setup() -> None:
    bundled = _bundled_checkpoints()
    assert set(bundled) == DEEPSILENCER_BUNDLED_MODELS
    setup = (_STANDALONE / "setup.sh").read_text()
    for filename in bundled.values():
        assert f'"${{WEIGHTS_DIR}}/{filename}"' in setup, f"setup.sh does not download {filename}"


def test_dispatch_payload_and_typed_output(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {"probabilities": [0.9, 0.1], "logits": [2.2, -2.2]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    config = DeepSilencerScoreConfig(model_checkpoint="kmer_seq_self_projection", batch_size=4)
    output = run_deepsilencer_score(DeepSilencerScoreInput(sequences=[_SILENCER, _NON_SILENCER]), config)

    assert captured == {
        "toolkit": "deepsilencer",
        "payload": {
            "operation": "score",
            "sequences": [_SILENCER, _NON_SILENCER],
            "model_checkpoint": "kmer_seq_self_projection",
            "batch_size": 4,
            "device": "cpu",
        },
    }
    assert [r.metrics.silencer_probability for r in output] == [0.9, 0.1]
    assert [r.metrics.silencer_logit for r in output] == [2.2, -2.2]
    assert output.model_checkpoint == "kmer_seq_self_projection"


def test_rejects_missing_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        module.ToolInstance, "dispatch", staticmethod(lambda *a, **k: {"probabilities": [], "logits": []})
    )
    with pytest.raises(ValueError, match="Expected 1 DeepSilencer predictions, got 0"):
        run_deepsilencer_score(DeepSilencerScoreInput(sequences=_SILENCER), DeepSilencerScoreConfig())


def test_export_csv_and_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        module.ToolInstance, "dispatch", staticmethod(lambda *a, **k: {"probabilities": [0.75], "logits": [1.1]})
    )
    output = run_deepsilencer_score(DeepSilencerScoreInput(sequences=_SILENCER), DeepSilencerScoreConfig())
    output.export(name="ds", export_path=tmp_path, file_format="csv")
    output.export(name="ds", export_path=tmp_path, file_format="json")
    assert (tmp_path / "ds.csv").read_text().splitlines()[1] == f"0,{_SILENCER},0.75,1.1"
    assert json.loads((tmp_path / "ds.json").read_text())["model_checkpoint"] == "kmer_seq"


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_deepsilencer_matches_upstream_tf1_predictions() -> None:
    """Both bundled weights reproduce the original Keras 2.3.1 / TF 1.15 outputs and rank the classes."""
    for checkpoint, reference in _UPSTREAM_REFERENCE.items():
        result = run_deepsilencer_score(
            DeepSilencerScoreInput(sequences=[_SILENCER, _NON_SILENCER]),
            DeepSilencerScoreConfig(model_checkpoint=checkpoint),
        )
        validate_output(result)
        assert result.tool_id == "deepsilencer-score"
        for item, (prob, logit) in zip(result.results, reference, strict=True):
            assert item.metrics.silencer_probability == pytest.approx(prob, abs=1e-5)
            assert item.metrics.silencer_logit == pytest.approx(logit, abs=1e-4)
        assert result.results[0].metrics.silencer_probability > 0.5 > result.results[1].metrics.silencer_probability


@pytest.mark.benchmark("deepsilencer-score")
@pytest.mark.slow
def test_deepsilencer_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark DeepSilencer on 1,000 random 200 bp sequences."""
    rng = random.Random(0)
    sequences = ["".join(rng.choice("ACGT") for _ in range(200)) for _ in range(1_000)]
    inputs = DeepSilencerScoreInput(sequences=sequences)
    result = benchmark_twice(request, "deepsilencer", lambda: run_deepsilencer_score(inputs, DeepSilencerScoreConfig()))

    validate_output(result)
    assert len(result.results) == len(sequences)
