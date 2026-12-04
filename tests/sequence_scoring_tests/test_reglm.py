"""Tests for the regLM yeast promoter regression oracle."""

import ast
import math
from pathlib import Path

import pytest

from proto_tools.tools.sequence_scoring.reglm import (
    REGLM_BUNDLED_CHECKPOINTS,
    RegLMScoreConfig,
    RegLMScoreInput,
    run_reglm_score,
)
from proto_tools.tools.sequence_scoring.reglm.reglm_score import example_input
from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = (
    Path(__file__).resolve().parents[2] / "proto_tools" / "tools" / "sequence_scoring" / "reglm" / "standalone"
)
_CORE = "AGTACGCCCAGGATCGTTCCTTTGGGCTAAACACGGAGTGGGGGTCTGACTGACCTTTGGGTCTGCTAAATACTTGCAGG"

# Upstream reference predictions for example_input(), from regLM's own EnformerModel on the original
# training stack (torch 1.13.1, pytorch-lightning 1.8.6, enformer-pytorch 0.8.6); see the toolkit README.
_UPSTREAM_EXPECTED = {
    "defined": [9.414130210876465, 5.024930477142334],
    "complex": [9.06767749786377, 6.5092997550964355],
}


def _worker_checkpoints() -> dict[str, str]:
    """Read ``_BUNDLED_CHECKPOINTS`` from the worker without importing it (it needs the tool env)."""
    tree = ast.parse((_STANDALONE / "inference.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "_BUNDLED_CHECKPOINTS":
            return ast.literal_eval(node.value)  # type: ignore[arg-type, no-any-return]
    raise AssertionError("_BUNDLED_CHECKPOINTS not found in inference.py")


# ── Validation ────────────────────────────────────────────────────────────────


def test_input_normalizes_and_rejects_non_acgt() -> None:
    assert RegLMScoreInput(sequences=_CORE.lower()).sequences == [_CORE]
    for bad in ("U", "N"):
        with pytest.raises(ValueError, match="other than A, C, G, T"):
            RegLMScoreInput(sequences=_CORE[:-1] + bad)


def test_run_rejects_wrong_lengths_before_dispatch() -> None:
    with pytest.raises(ValueError, match="is 81 bp"):
        run_reglm_score(RegLMScoreInput(sequences=_CORE + "A"), RegLMScoreConfig(pad_short_sequences=True))
    with pytest.raises(ValueError, match="set pad_short_sequences=True"):
        run_reglm_score(RegLMScoreInput(sequences=_CORE[:70]), RegLMScoreConfig())


def test_remote_rejects_local_checkpoint_only() -> None:
    assert RegLMScoreConfig(model_checkpoint="complex").remote_unsupported_reason("modal") is None
    assert "local file" in (RegLMScoreConfig(model_checkpoint="/x/model.ckpt").remote_unsupported_reason("modal") or "")


def test_worker_and_setup_cover_every_bundled_checkpoint() -> None:
    """The host names, the worker's table and setup.sh's extraction list stay in sync."""
    worker = _worker_checkpoints()
    assert set(worker) == set(REGLM_BUNDLED_CHECKPOINTS)
    setup = (_STANDALONE / "setup.sh").read_text()
    for relative in worker.values():
        assert Path(relative).name in setup, f"setup.sh does not fetch {relative}"


def test_dispatch_payload_and_padding_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    import proto_tools.tools.sequence_scoring.reglm.reglm_score as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {"scores": [9.5, 3.25]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_reglm_score(
        RegLMScoreInput(sequences=[_CORE, _CORE[:60]]),
        RegLMScoreConfig(model_checkpoint="complex", pad_short_sequences=True),
    )

    assert captured["toolkit"] == "reglm"
    assert captured["payload"]["model_checkpoint"] == "complex"
    assert captured["payload"]["seq_len"] == 80
    assert captured["payload"]["sequences"] == [_CORE, _CORE[:60]]
    assert [r.metrics["expression"] for r in output.results] == [9.5, 3.25]
    assert [r.padded for r in output.results] == [False, True]
    assert output.model_checkpoint == "complex"


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_reglm_score_matches_upstream_reference() -> None:
    """Both bundled models reproduce regLM's own predictions on the example cores."""
    for checkpoint, expected in _UPSTREAM_EXPECTED.items():
        result = run_reglm_score(example_input(), RegLMScoreConfig(model_checkpoint=checkpoint))

        validate_output(result)
        assert result.tool_id == "reglm-score"
        got = [r.metrics["expression"] for r in result.results]
        assert got == pytest.approx(expected, abs=1e-4), (checkpoint, got)


@pytest.mark.uses_env
def test_reglm_score_pads_short_sequences() -> None:
    """A padded short core scores to a finite value distinct from the full core."""
    result = run_reglm_score(RegLMScoreInput(sequences=[_CORE, _CORE[:72]]), RegLMScoreConfig(pad_short_sequences=True))

    full, short = (r.metrics["expression"] for r in result.results)
    assert math.isfinite(short) and short >= 0.0
    assert short != full


@pytest.mark.benchmark("reglm-score")
@pytest.mark.slow
@pytest.mark.uses_env
def test_reglm_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark reglm-score on 10000 random 80 bp promoter cores (cold + warm)."""
    inputs = RegLMScoreInput(sequences=random_dna_sequences(n=10000, length=80, seed=0))
    config = RegLMScoreConfig()

    result = benchmark_twice(request, "reglm", lambda: run_reglm_score(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)

    assert len(result.results) == 10000
    assert all(math.isfinite(r.metrics["expression"]) and r.metrics["expression"] >= 0.0 for r in result.results)
