"""Tests for the REBECA 5' UTR expression tool."""

from pathlib import Path

import pytest

from proto_tools.tools.sequence_scoring.rebeca import (
    RebecaPrediction,
    RebecaScoreConfig,
    RebecaScoreInput,
    RebecaScoreOutput,
    run_rebeca_score,
)
from proto_tools.tools.sequence_scoring.rebeca.rebeca_score import _BUNDLED_MODELS
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.tool_infra_tests.test_export_functionality import (
    validate_export_output,
    validate_output,
)

_persistent_tool = make_persistent_fixture("rebeca", gpu=False)

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_scoring/rebeca/standalone"

# Kuo et al. arti-context test-set UTRs: measured log-fluorescence 1.67 (weak) and 11.7 (strong).
_WEAK = "UUUGUUUCUAGAACCUCUUCCCAUUUAAGA"
_STRONG = "UUUGUUUCUAGAACCUUAAGGAGGUUAAGA"
# Upstream predictions saved by rebeca/test.py (complete_outut_starting_model.csv in the Zenodo
# snapshot): exp_123_random (fepb) on the arti test set and exp_142_rep_random (kuo_all) on Bonde.
_UPSTREAM = {
    "fepb": [
        ("UUUGUUUCUAGAACCUAACACCCUUUAAGA", 4.2023210525512695),
        ("UUUGUUUCUAGAACCUGGUACGUCAUAAGA", 6.439263820648193),
    ],
    "kuo_all": [
        ("CTACTAGAGATTAAAGTGCGGAAATACTAG", 7.369572639465332),
        ("CTACTAGAGATTAAAGCTGATTAATACTAG", 4.959857940673828),
    ],
}


# ── Input validation ─────────────────────────────────────────────────────


def test_input_single_sequence_normalization():
    inp = RebecaScoreInput(sequences=_WEAK.lower())
    assert inp.sequences == [_WEAK]


@pytest.mark.parametrize("seq", [_WEAK + "A", _WEAK[:-1], _WEAK[:-1] + "N"])
def test_input_rejects_wrong_length_or_alphabet(seq):
    with pytest.raises(ValueError, match="exactly 30 nt"):
        RebecaScoreInput(sequences=[seq])


# ── Config ────────────────────────────────────────────────────────────────


def test_remote_rejects_local_checkpoint_only():
    assert RebecaScoreConfig().remote_unsupported_reason("modal") is None  # type: ignore[arg-type]
    reason = RebecaScoreConfig(model_checkpoint="fine_tuned.pth").remote_unsupported_reason("modal")  # type: ignore[arg-type]
    assert reason is not None and "local file" in reason


def test_setup_fetches_every_bundled_checkpoint():
    """Every bundled name resolves to a file that fetch_checkpoints.py downloads and setup.sh runs it."""
    fetcher = (_STANDALONE / "fetch_checkpoints.py").read_text()
    runner = (_STANDALONE / "inference.py").read_text()
    assert "fetch_checkpoints.py" in (_STANDALONE / "setup.sh").read_text()
    for name in _BUNDLED_MODELS:
        assert f'"{name}": "{name}.pth"' in runner, f"inference.py does not map {name}"
        assert f'"{name}.pth": (' in fetcher, f"fetch_checkpoints.py does not fetch {name}.pth"


# ── Export ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_output():
    return RebecaScoreOutput(results=[RebecaPrediction(sequence_id="seq_0", log_fluorescence=7.5)])


def test_export_csv(sample_output, tmp_path):
    sample_output.export(name="rebeca", export_path=str(tmp_path), file_format="csv")
    assert validate_export_output(tmp_path / "rebeca.csv")


def test_export_json(sample_output, tmp_path):
    sample_output.export(name="rebeca", export_path=str(tmp_path), file_format="json")
    assert validate_export_output(tmp_path / "rebeca.json")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
@pytest.mark.parametrize("checkpoint", sorted(_UPSTREAM))
def test_rebeca_matches_upstream_predictions(checkpoint):
    """Both bundled checkpoints reproduce the predictions saved by the rebeca package's test script."""
    seqs, expected = zip(*_UPSTREAM[checkpoint], strict=True)
    result = run_rebeca_score(RebecaScoreInput(sequences=list(seqs)), RebecaScoreConfig(model_checkpoint=checkpoint))
    validate_output(result)
    for prediction, value in zip(result.results, expected, strict=True):
        assert prediction.log_fluorescence == pytest.approx(value, abs=1e-4)


@pytest.mark.uses_env
def test_rebeca_strong_sd_outscores_weak():
    """A consensus Shine-Dalgarno UTR is predicted stronger than one without, and batching does not matter."""
    a = run_rebeca_score(RebecaScoreInput(sequences=[_WEAK, _STRONG]), RebecaScoreConfig(batch_size=1))
    b = run_rebeca_score(RebecaScoreInput(sequences=[_STRONG, _WEAK]), RebecaScoreConfig())
    weak, strong = a.results
    assert 0.0 < weak.log_fluorescence < strong.log_fluorescence < 20.0
    assert [r.sequence_id for r in a.results] == ["seq_0", "seq_1"]
    assert strong.log_fluorescence == pytest.approx(b.results[0].log_fluorescence, abs=1e-5)
    assert weak.log_fluorescence == pytest.approx(b.results[1].log_fluorescence, abs=1e-5)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("rebeca-score")
@pytest.mark.slow
def test_rebeca_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark rebeca-score: 1024 SD variants in the arti context (cold + warm)."""
    bases = "ACGU"
    sequences = [
        "UUUGUUUCUAGAACCU" + "".join(bases[(i >> s) & 3] for s in range(0, 10, 2)) + "GAGGUUAAG" for i in range(1024)
    ]
    inputs = RebecaScoreInput(sequences=sequences)
    result = benchmark_twice(request, "rebeca-score", lambda: run_rebeca_score(inputs, RebecaScoreConfig()))
    validate_output(result)
    assert len(result.results) == 1024
