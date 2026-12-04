"""Tests for the tRNAscan-SE tool."""

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    TrnaPrediction,
    TrnascanSEScanConfig,
    TrnascanSEScanInput,
    TrnascanSEScanOutput,
    TrnascanSESequenceResult,
    run_trnascan_se_scan,
)
from tests.tool_infra_tests.test_export_functionality import validate_export_output

# Escherichia coli tRNA-Phe (pheV).
_TRNA_PHE = "GCCCGGATAGCTCAGTCGGTAGAGCAGGGGATTGAAAATCCCCGTGTCCTTGGTTCGATTCCGAGTCCGGGCACCA"
_FLANK_5, _FLANK_3 = "ATTGCAGTCCTAGGCATTAGCC", "GGATCCATTAGCAATCGGATCA"
_TRNA_PHE_RC = _TRNA_PHE[::-1].translate(str.maketrans("ACGT", "TGCA"))


def _prediction(**overrides: object) -> TrnaPrediction:
    fields: dict[str, object] = {
        "trna_number": 1,
        "start": 1,
        "end": 76,
        "strand": "+",
        "isotype": "Phe",
        "anticodon": "GAA",
        "score": 75.3,
    }
    fields.update(overrides)
    return TrnaPrediction(**fields)  # type: ignore[arg-type]


# ── Input validation ─────────────────────────────────────────────────────────


def test_input_normalizes_rna_to_dna():
    inputs = TrnascanSEScanInput(sequences="gcc cgg\nauag")
    assert inputs.sequences == ["GCCCGGATAG"]


def test_input_rejects_non_nucleotide_characters():
    with pytest.raises(ValidationError, match="non-nucleotide characters: J"):
        TrnascanSEScanInput(sequences=["ACGTJ"])


def test_input_rejects_empty_sequence():
    with pytest.raises(ValidationError, match="sequence 0 is empty"):
        TrnascanSEScanInput(sequences=[""])


# ── Data model properties and export ─────────────────────────────────────────


def test_prediction_is_pseudogene():
    assert _prediction(note="pseudo").is_pseudogene
    assert not _prediction().is_pseudogene


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    output = TrnascanSEScanOutput(
        results=[
            TrnascanSESequenceResult(sequence_id="seq_0", trnas=[_prediction(isotype_scores={"Phe": 104.8})]),
            TrnascanSESequenceResult(sequence_id="seq_1"),
        ]
    )
    output.export(name="trnascan", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"trnascan.{file_format}")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_trnascan_se_scan_finds_phe_trna_on_both_strands():
    """The E. coli tRNA-Phe is found with anticodon GAA on the plus strand and, reverse-complemented, the minus."""
    sequences = [_TRNA_PHE, _FLANK_5 + _TRNA_PHE_RC + _FLANK_3, "ACGT" * 30]
    result = run_trnascan_se_scan(
        TrnascanSEScanInput(sequences=sequences), TrnascanSEScanConfig(search_mode="bacterial")
    )
    assert result.success and result.tool_id == "trnascan-se-scan"
    plus, minus, background = result.results
    assert [(t.isotype, t.anticodon, t.strand) for t in plus.trnas] == [("Phe", "GAA", "+")]
    assert (plus.trnas[0].start, plus.trnas[0].end) == (1, 76)
    assert (plus.trnas[0].anticodon_start, plus.trnas[0].anticodon_end) == (34, 36)
    assert plus.trnas[0].isotype_model == "Phe"
    assert max(plus.trnas[0].isotype_scores, key=plus.trnas[0].isotype_scores.__getitem__) == "Phe"
    assert len(plus.trnas[0].secondary_structure) == len(plus.trnas[0].sequence) == 76
    trna = minus.trnas[0]
    offset = len(_FLANK_5)
    assert (trna.strand, trna.start, trna.end) == ("-", offset + 76, offset + 1)
    assert (trna.anticodon_start, trna.anticodon_end) == (offset + 76 - 33, offset + 76 - 35)
    assert background.trnas == []


@pytest.mark.uses_env
def test_trnascan_se_scan_score_threshold_filters():
    """A threshold above the tRNA's ~75-bit score drops it."""
    result = run_trnascan_se_scan(
        TrnascanSEScanInput(sequences=[_TRNA_PHE]), TrnascanSEScanConfig(search_mode="bacterial", score_threshold=90)
    )
    assert result.results[0].trnas == []


@pytest.mark.benchmark("trnascan-se-scan")
@pytest.mark.slow
@pytest.mark.uses_env
def test_trnascan_se_scan_benchmark(request):
    """Benchmark trnascan-se-scan on 50 random 2 kb sequences, each carrying the E. coli tRNA-Phe (cold + warm)."""
    from tests.conftest import benchmark_twice, random_dna_sequences

    backgrounds = random_dna_sequences(n=50, length=2_000, seed=0)
    sequences = [bg[:1_000] + _TRNA_PHE + bg[1_000:] for bg in backgrounds]
    inputs = TrnascanSEScanInput(sequences=sequences)
    config = TrnascanSEScanConfig(search_mode="bacterial")
    result = benchmark_twice(request, "trnascan_se", lambda: run_trnascan_se_scan(inputs, config))
    assert result.success and len(result.results) == 50
    assert all(any(t.isotype == "Phe" for t in r.trnas) for r in result.results)
