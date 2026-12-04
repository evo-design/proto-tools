"""Tests for the OSTIR translation initiation rate tool."""

import pytest

from proto_tools.tools.gene_annotation.ostir import (
    OstirConfig,
    OstirInput,
    OstirOutput,
    OstirPrediction,
    OstirSequenceResult,
    run_ostir,
)
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.tool_infra_tests.test_export_functionality import (
    validate_export_output,
    validate_output,
)

_persistent_tool = make_persistent_fixture("ostir", gpu=False)

# OSTIR's README example: start codons AUG at 31, GUG at 41 and AUG at 49 (1-indexed).
_README_SEQUENCE = "ACUUCUAAUUUAUUCUAUUUAUUCGCGGAUAUGCAUAGGAGUGCUUCGAUGUCAU"


def _make_prediction(start_position: int = 31, expression: float = 100.0) -> OstirPrediction:
    return OstirPrediction(
        start_codon="AUG",
        start_position=start_position,
        expression=expression,
        rbs_distance_bp=5,
        dG_total=-2.0,
        dG_rRNA_mRNA=-9.0,
        dG_mRNA=-4.0,
        dG_spacing=0.0,
        dG_standby=0.0,
        dG_start_codon=-1.194,
    )


# ── Input validation ─────────────────────────────────────────────────────


def test_input_single_sequence_normalization():
    inp = OstirInput(sequences="ACGU")
    assert inp.sequences == ["ACGU"]


def test_input_rejects_non_nucleotide_characters():
    with pytest.raises(ValueError, match="only A, C, G, T or U"):
        OstirInput(sequences=["ACGTN"])


def test_input_broadcasts_single_start_position():
    inp = OstirInput(sequences=["AAAAATGAAA", "CCCCATGCCC"], start_positions=5)
    assert inp.start_positions == [5, 5]


def test_input_rejects_start_position_past_end():
    with pytest.raises(ValueError, match="outside sequence 0"):
        OstirInput(sequences=["AAAATG"], start_positions=[7])


def test_config_rejects_non_nucleotide_anti_shine_dalgarno():
    with pytest.raises(ValueError, match="anti_shine_dalgarno"):
        OstirConfig(anti_shine_dalgarno="ACCTCCTTN")


# ── Data model properties ────────────────────────────────────────────────


def test_sequence_result_max_expression():
    result = OstirSequenceResult(
        sequence_id="seq_0", predictions=[_make_prediction(31, 10.0), _make_prediction(40, 250.0)]
    )
    assert result.max_expression == 250.0


def test_sequence_result_max_expression_empty():
    assert OstirSequenceResult(sequence_id="seq_0").max_expression is None


# ── Export ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_output():
    result = OstirSequenceResult(sequence_id="seq_0", predictions=[_make_prediction()])
    return OstirOutput(results=[result])


def test_export_csv(sample_output, tmp_path):
    sample_output.export(name="ostir", export_path=str(tmp_path), file_format="csv")
    assert validate_export_output(tmp_path / "ostir.csv")


def test_export_json(sample_output, tmp_path):
    sample_output.export(name="ostir", export_path=str(tmp_path), file_format="json")
    assert validate_export_output(tmp_path / "ostir.json")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_ostir_scores_readme_example():
    """Every start codon of the README example is scored, in position order, with a positive rate."""
    result = run_ostir(OstirInput(sequences=[_README_SEQUENCE]), OstirConfig())
    validate_output(result)
    predictions = result.results[0].predictions
    assert [(p.start_codon, p.start_position) for p in predictions] == [("AUG", 31), ("GUG", 41), ("AUG", 49)]
    assert all(p.expression > 0 for p in predictions)


@pytest.mark.uses_env
def test_ostir_start_position_selects_one_codon():
    """A start position restricts OSTIR to that codon; other sequences in the batch scan all codons."""
    seq = "TTCTAGATGAGAATAAGGTTATGGCGAGCTCTGAAGACGTTATCAAAGAGTTCATGCGTTTCAAAGTTCGTATGGAAGGT"
    result = run_ostir(OstirInput(sequences=[seq, seq], start_positions=[21, None]), OstirConfig())
    validate_output(result)
    assert [p.start_position for p in result.results[0].predictions] == [21]
    assert len(result.results[1].predictions) > 1
    scanned = {p.start_position: p for p in result.results[1].predictions}
    assert scanned[21].expression == pytest.approx(result.results[0].predictions[0].expression)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("ostir")
@pytest.mark.slow
def test_ostir_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark ostir: 50 RBS variants in front of one start codon (cold + warm)."""
    bases = "ACGT"
    sequences = [
        "TTCTAGA" + "".join(bases[(i >> shift) & 3] for shift in (8, 6, 4, 2, 0)) + "AGGAGGTTATGGCGAGCTCTGAAGACGTTATC"
        for i in range(50)
    ]
    inputs = OstirInput(sequences=sequences, start_positions=[21])
    result = benchmark_twice(request, "ostir", lambda: run_ostir(inputs, OstirConfig()))
    validate_output(result)
    assert len(result.results) == 50
