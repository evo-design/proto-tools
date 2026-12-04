"""Tests for EternaFold RNA secondary structure prediction."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

from proto_tools.tools.structure_prediction import (
    EternaFoldPredictionConfig,
    EternaFoldPredictionInput,
    run_eternafold_prediction,
)
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

# ── Constants ────────────────────────────────────────────────────────────────
_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/structure_prediction/eternafold/standalone"
# Hammerhead ribozyme (test.seq) and its outputs as printed in the EternaFold v1.3.1 README.
_HHR = "CGCUGUCUGUACUUGUAUCAGUACACUGACGAGUCCCUAAAGGACGAAACAGCG"
_HHR_MEA = "(((((((((((((......))))))..)....((((.....))))...))))))"
_HHR_LOG_PARTITION = 13.7489
_HHR_P_1_54 = 0.815493
_HAIRPIN = "GGGAAACCCAUAGCUUUUGCUAUGGG"


@pytest.fixture
def run_module(monkeypatch):
    """Import standalone/run.py (stdlib-only) with the shipped standalone_helpers on its import path."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("_eternafold_run", _STANDALONE / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Validation ───────────────────────────────────────────────────────────────


def test_eternafold_input_normalizes_sequences():
    """A single string becomes a batch; case and T are normalized to uppercase RNA."""
    assert EternaFoldPredictionInput(sequences="gcgcttttgcgc").sequences == ["GCGCUUUUGCGC"]


def test_eternafold_input_rejects_invalid_nucleotides():
    with pytest.raises(ValueError, match="invalid nucleotide characters: X"):
        EternaFoldPredictionInput(sequences=["GCGCXGCGC"])


def test_eternafold_input_rejects_empty_sequence():
    with pytest.raises(ValueError, match="is empty"):
        EternaFoldPredictionInput(sequences=["GCGC", ""])


def test_eternafold_config_rejects_pair_probabilities_with_viterbi():
    with pytest.raises(ValueError, match="requires estimator"):
        EternaFoldPredictionConfig(estimator="viterbi", return_pair_probabilities=True)


# ── Standalone command and parsing ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("estimator", "flags"),
    [("mea", ["--gamma", "2.0"]), ("centroid", ["--centroid", "--gamma", "2.0"]), ("viterbi", ["--viterbi"])],
)
def test_eternafold_command_maps_estimator_to_cli_flags(run_module, estimator, flags):
    payload = {"estimator": estimator, "gamma": 2.0, "pair_probability_cutoff": 1e-5}
    command = run_module._predict_command([Path("a"), Path("b")], Path("parens"), None, payload)
    assert command[1:6] == ["predict", "a", "b", "--params", str(run_module._PARAMS)]
    assert command[6:] == [*flags, "--parens", "parens"]


def test_eternafold_command_requests_posteriors(run_module):
    payload = {"estimator": "mea", "gamma": 6.0, "pair_probability_cutoff": 1e-5}
    command = run_module._predict_command([Path("a")], Path("p/seq_0"), Path("q/seq_0"), payload)
    assert command[-3:] == ["--posteriors", "1e-05", "q/seq_0"]


def test_eternafold_parses_parens_and_posteriors(run_module):
    parens = f">seq_0\n{_HHR}\n>structure\n{_HHR_MEA}\n"
    assert run_module._parse_parens(parens, _HHR) == _HHR_MEA
    with pytest.raises(ValueError, match="does not match"):
        run_module._parse_parens(parens, _HAIRPIN)

    posteriors = "1 G 3:0.5 4:1e-05\n2 G\n3 C\n4 C\n"
    assert run_module._parse_posteriors(posteriors, 4) == [
        {"i": 1, "j": 3, "probability": 0.5},
        {"i": 1, "j": 4, "probability": 1e-05},
    ]
    with pytest.raises(ValueError, match="expected 5 posterior rows"):
        run_module._parse_posteriors(posteriors, 5)


def test_eternafold_parses_partition_in_input_order(run_module):
    stdout = 'Log partition coefficient for "/t/in/seq_1": 2.5\nLog partition coefficient for "/t/in/seq_0": -0.25\n'
    files = [Path("/t/in/seq_0"), Path("/t/in/seq_1")]
    assert run_module._parse_partition(stdout, files) == [-0.25, 2.5]
    with pytest.raises(ValueError, match="no log partition coefficient for 1 of 3"):
        run_module._parse_partition(stdout, [*files, Path("/t/in/seq_2")])


def test_eternafold_rejects_mismatched_worker_output(monkeypatch):
    import proto_tools.tools.structure_prediction.eternafold.eternafold_prediction as module

    fake = {"results": [{"sequence": "ACGU", "structure": "...", "log_partition_coefficient": 0.0}]}
    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(lambda *args, **kwargs: fake))
    with pytest.raises(ValueError, match="does not match its input"):
        run_eternafold_prediction(EternaFoldPredictionInput(sequences=["ACGU"]), EternaFoldPredictionConfig())


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_eternafold_reproduces_readme_hammerhead():
    """The README's MEA structure, log partition coefficient and P(1, 54) are reproduced for test.seq."""
    config = EternaFoldPredictionConfig(return_pair_probabilities=True)
    result = run_eternafold_prediction(EternaFoldPredictionInput(sequences=[_HHR]), config)

    validate_output(result)
    assert result.tool_id == "eternafold-prediction"
    hhr = result.results[0]
    assert hhr.structure == _HHR_MEA
    assert hhr.log_partition_coefficient == pytest.approx(_HHR_LOG_PARTITION, abs=1e-4)
    assert hhr.pair_probabilities is not None
    pairs = {(pair.i, pair.j): pair.probability for pair in hhr.pair_probabilities}
    assert pairs[(1, 54)] == pytest.approx(_HHR_P_1_54, abs=1e-6)
    assert all(pair.i < pair.j and pair.probability >= 1e-5 for pair in hhr.pair_probabilities)
    for position in range(1, len(_HHR) + 1):
        paired = sum(p for (i, j), p in pairs.items() if position in (i, j))
        assert paired <= 1 + 1e-4


@pytest.mark.uses_env
def test_eternafold_batches_keep_order_across_estimators():
    """A batch folds in input order; every estimator returns a nested structure of the input length."""
    sequences = [_HAIRPIN.replace("U", "T"), _HHR]
    for estimator in ("mea", "centroid", "viterbi"):
        config = EternaFoldPredictionConfig(estimator=estimator)
        result = run_eternafold_prediction(EternaFoldPredictionInput(sequences=sequences), config)
        assert [r.sequence for r in result.results] == [_HAIRPIN, _HHR]
        assert all(len(r.structure) == len(r.sequence) for r in result.results)
        assert result.results[1].log_partition_coefficient == pytest.approx(_HHR_LOG_PARTITION, abs=1e-4)
        assert "(" in result.results[0].structure


@pytest.mark.benchmark("eternafold-prediction")
@pytest.mark.slow
def test_eternafold_prediction_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark EternaFold on 200 random 120-nt RNAs with pair probabilities."""
    rng = random.Random(0)
    sequences = ["".join(rng.choices("ACGU", k=120)) for _ in range(200)]
    inputs = EternaFoldPredictionInput(sequences=sequences)
    config = EternaFoldPredictionConfig(return_pair_probabilities=True)
    result = benchmark_twice(request, "eternafold", lambda: run_eternafold_prediction(inputs, config))

    validate_output(result)
    assert len(result.results) == len(sequences)
