"""Tests for IPknot pseudoknot-aware RNA secondary structure prediction."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

from proto_tools.tools.structure_prediction import (
    IPknotPredictionConfig,
    IPknotPredictionInput,
    run_ipknot_prediction,
)
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

# ── Constants ────────────────────────────────────────────────────────────────
_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/structure_prediction/ipknot/standalone"
# drz_Ppac_1_1 from the IPknot README; IPknot v1.1.0 defaults predict a two-level pseudoknot for it.
_DRZ = "GACUCGCUUGACUGUUCACCUCCCCGUGGUGCGAGUUGGACACCCACCACUCGCAUUCUUCACCUAUUGUUUAAUUGUGCUUGUGGUGGGUGACUGAGAAACAGUC"
_DRZ_STRUCTURE = (
    ".(((((...[[[[[[[((((.......))))))))).((.((((((((((..((((....................))))..)))))))))).))....]]]]]]]"
)
_HAIRPIN = "GGGAAACCCAUAGCUUUUGCUAUGGG"
# 262-nt input on which IPknot v1.1.0 crashes when -E is passed.
_LONG = (
    "GAGGAAAGUCCCGCCUCCAGAUCAAGGGAAGUCCCGCGAGGGACAAGGGUAGUACCCUUGGCAACUGCACAGAAAACUUACCCCUAAAUAUUCAAUGAGG"
    "AUUUGAUUCGACUCUUACCUUGGCGACAAGGUAAGAUAGAUGAAGAGAAUAUUUAGGGGUUGAAACGCAGUCCUUCCCGGAGCAAGUAGGGGGGUCAAUG"
    "AGAAUGAUCUGAAGACCUCCCUUGACGCAUAGUCGAAUCCCCCAAAUACAGAAGCGGGCUUA"
)


@pytest.fixture
def run_module(monkeypatch):
    """Import standalone/run.py (stdlib-only) with the shipped standalone_helpers on its import path."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("_ipknot_run", _STANDALONE / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Validation ───────────────────────────────────────────────────────────────


def test_ipknot_input_normalizes_sequences():
    """A single string becomes a batch; case and T are normalized to uppercase RNA."""
    assert IPknotPredictionInput(sequences="gcgcttttgcgc").sequences == ["GCGCUUUUGCGC"]


def test_ipknot_input_rejects_invalid_nucleotides():
    with pytest.raises(ValueError, match="invalid nucleotide characters: X"):
        IPknotPredictionInput(sequences=["GCGCXGCGC"])


def test_ipknot_input_rejects_empty_sequence():
    with pytest.raises(ValueError, match="is empty"):
        IPknotPredictionInput(sequences=["GCGC", ""])


@pytest.mark.parametrize("level", ["0.5_0.25", "auto", "1", ".125"])
def test_ipknot_config_accepts_threshold_levels(level):
    assert IPknotPredictionConfig(thresholds=[level, "auto"]).thresholds == [level, "auto"]


@pytest.mark.parametrize(("level", "message"), [("0.5,0.25", "must be 'auto'"), ("0", r"in \(0, 1\]"), ("2", "in")])
def test_ipknot_config_rejects_bad_threshold_levels(level, message):
    with pytest.raises(ValueError, match=message):
        IPknotPredictionConfig(thresholds=[level])


# ── Standalone command and parsing ───────────────────────────────────────────


def test_ipknot_command_maps_config_to_cli_flags(run_module):
    run = run_module
    payload = {
        "model": "ViennaRNA",
        "thresholds": ["0.5_0.25", "auto"],
        "refinement": 0,
        "allow_isolated": True,
        "levelwise": False,
        "beam_size": 0,
    }
    command = run._build_command(Path("in.fa"), payload)
    assert command[1:] == [
        "-e",
        "ViennaRNA",
        "-t",
        "0.5_0.25",
        "-t",
        "auto",
        "-r",
        "0",
        "--beam-size",
        "0",
        "-i",
        "-u",
        "in.fa",
    ]


def test_ipknot_output_parsing_keeps_order(run_module):
    run = run_module
    stdout = f">seq_0\n{_DRZ}\n{_DRZ_STRUCTURE}\n>seq_1\nACGU\n....\n"
    results = run._parse_output(stdout, 2)
    assert results[0] == {"sequence": _DRZ, "structure": _DRZ_STRUCTURE}
    assert results[1] == {"sequence": "ACGU", "structure": "...."}
    with pytest.raises(ValueError, match="expected 9 output lines"):
        run._parse_output(stdout, 3)


def test_ipknot_rejects_mismatched_worker_output(monkeypatch):
    import proto_tools.tools.structure_prediction.ipknot.ipknot_prediction as module

    fake = {"results": [{"sequence": "ACGU", "structure": "..."}]}
    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(lambda *args, **kwargs: fake))
    with pytest.raises(ValueError, match="does not match its input"):
        run_ipknot_prediction(IPknotPredictionInput(sequences=["ACGU"]), IPknotPredictionConfig())


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_ipknot_predicts_readme_pseudoknot():
    """Default settings reproduce the v1.1.0 pseudoknotted fold of drz_Ppac_1_1 and fold a hairpin."""
    result = run_ipknot_prediction(IPknotPredictionInput(sequences=[_DRZ, _HAIRPIN.replace("U", "T")]))

    validate_output(result)
    assert result.tool_id == "ipknot-prediction"
    drz, hairpin = result.results
    assert drz.structure == _DRZ_STRUCTURE
    assert hairpin.sequence == _HAIRPIN
    assert hairpin.structure == "......((((((((....))))))))"


@pytest.mark.uses_env
def test_ipknot_folds_a_262_nt_rna():
    """A 262-nt RNA folds; IPknot v1.1.0 segfaults on it with -E, which the wrapper therefore never passes."""
    result = run_ipknot_prediction(IPknotPredictionInput(sequences=[_LONG]))
    assert len(result.results[0].structure) == len(_LONG)


@pytest.mark.uses_env
def test_ipknot_single_level_has_no_pseudoknot():
    """One threshold level yields a nested structure without crossing brackets."""
    config = IPknotPredictionConfig(thresholds=["auto"], model="LinearPartition-V")
    structure = run_ipknot_prediction(IPknotPredictionInput(sequences=[_DRZ]), config).results[0].structure

    assert "[" not in structure and "(" in structure
    assert len(structure) == len(_DRZ)


@pytest.mark.benchmark("ipknot-prediction")
@pytest.mark.slow
def test_ipknot_prediction_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark IPknot on 200 random 120-nt RNAs."""
    rng = random.Random(0)
    sequences = ["".join(rng.choices("ACGU", k=120)) for _ in range(200)]
    inputs = IPknotPredictionInput(sequences=sequences)
    result = benchmark_twice(request, "ipknot", lambda: run_ipknot_prediction(inputs, IPknotPredictionConfig()))

    validate_output(result)
    assert len(result.results) == len(sequences)
