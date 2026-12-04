"""Tests for the SAPIENs uASPIre RBS strength tool."""

import pytest

from proto_tools.tools.sequence_scoring.sapiens_rbs import (
    SapiensRBSPrediction,
    SapiensRBSScoreConfig,
    SapiensRBSScoreInput,
    SapiensRBSScoreOutput,
    run_sapiens_rbs_score,
)
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.tool_infra_tests.test_export_functionality import (
    validate_export_output,
    validate_output,
)

_persistent_tool = make_persistent_fixture("sapiens_rbs", gpu=False)

_STRONG = "TTTAAGAAGGAGATATA"  # consensus Shine-Dalgarno core AGGAGA
_WEAK = "TTTACCACTTCCATATA"  # same flanks, SD core replaced


# ── Input validation ─────────────────────────────────────────────────────


def test_input_single_sequence_normalization():
    inp = SapiensRBSScoreInput(sequences=_STRONG.lower())
    assert inp.sequences == [_STRONG]


def test_input_rejects_wrong_length():
    with pytest.raises(ValueError, match="exactly 17 nt"):
        SapiensRBSScoreInput(sequences=[_STRONG + "A"])


def test_input_rejects_non_acgt():
    with pytest.raises(ValueError, match="exactly 17 nt"):
        SapiensRBSScoreInput(sequences=["TTTAAGAAGGAGATATN"])


# ── Export ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_output():
    return SapiensRBSScoreOutput(results=[SapiensRBSPrediction(sequence_id="seq_0", strength=0.7, uncertainty=0.05)])


def test_export_csv(sample_output, tmp_path):
    sample_output.export(name="sapiens_rbs", export_path=str(tmp_path), file_format="csv")
    assert validate_export_output(tmp_path / "sapiens_rbs.csv")


def test_export_json(sample_output, tmp_path):
    sample_output.export(name="sapiens_rbs", export_path=str(tmp_path), file_format="json")
    assert validate_export_output(tmp_path / "sapiens_rbs.json")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_sapiens_strong_sd_outscores_weak():
    """A consensus Shine-Dalgarno core is predicted stronger than the same RBS without it."""
    result = run_sapiens_rbs_score(SapiensRBSScoreInput(sequences=[_STRONG, _WEAK]), SapiensRBSScoreConfig())
    validate_output(result)
    strong, weak = result.results
    assert 0.0 <= weak.strength < strong.strength <= 1.0
    assert strong.uncertainty > 0 and weak.uncertainty > 0


@pytest.mark.uses_env
def test_sapiens_batch_size_does_not_change_predictions():
    """Predictions are per sequence: batching and order do not change them."""
    seqs = [_STRONG, _WEAK, "AAAAAACAGTCTAGATT"]
    a = run_sapiens_rbs_score(SapiensRBSScoreInput(sequences=seqs), SapiensRBSScoreConfig(batch_size=1))
    b = run_sapiens_rbs_score(SapiensRBSScoreInput(sequences=seqs[::-1]), SapiensRBSScoreConfig())
    assert [r.sequence_id for r in a.results] == ["seq_0", "seq_1", "seq_2"]
    for x, y in zip(a.results, b.results[::-1], strict=True):
        assert x.strength == pytest.approx(y.strength, abs=1e-6)
        assert x.uncertainty == pytest.approx(y.uncertainty, abs=1e-6)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("sapiens-rbs-score")
@pytest.mark.slow
def test_sapiens_rbs_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark sapiens-rbs-score: 1024 RBS variants (cold + warm)."""
    bases = "ACGT"
    sequences = ["TTT" + "".join(bases[(i >> s) & 3] for s in range(0, 10, 2)) + "GGAGATATA" for i in range(1024)]
    inputs = SapiensRBSScoreInput(sequences=sequences)
    result = benchmark_twice(
        request, "sapiens-rbs-score", lambda: run_sapiens_rbs_score(inputs, SapiensRBSScoreConfig())
    )
    validate_output(result)
    assert len(result.results) == 1024
