"""Tests for the Cas-OFFinder off-target search tool."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    CasOffinderGuideResult,
    CasOffinderSearchConfig,
    CasOffinderSearchInput,
    CasOffinderSearchOutput,
    CasOffinderSite,
    run_cas_offinder_search,
)
from tests.tool_infra_tests.test_export_functionality import validate_export_output

_REFERENCE = (
    Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_alignment/cas_offinder/example_reference.fasta"
)
# The example reference holds the EMX1 guide's on-target (+, 101-123), a 1-mismatch site (+, 301-323)
# and a 2-mismatch site on the minus strand (451-473).
_EMX1 = "GAGTCCGAGCAGAAGAAGAA"


def _site(**overrides: object) -> CasOffinderSite:
    fields: dict[str, object] = {
        "chromosome": "chr1",
        "start": 101,
        "end": 123,
        "strand": "+",
        "site_sequence": _EMX1 + "TGG",
        "mismatches": 0,
    }
    fields.update(overrides)
    return CasOffinderSite(**fields)  # type: ignore[arg-type]


# ── Validation ───────────────────────────────────────────────────────────────


def test_input_normalizes_single_rna_guide():
    inputs = CasOffinderSearchInput(guides="gaguccgagc", reference_fasta="ref.fa")
    assert inputs.guides == ["GAGTCCGAGC"]


def test_input_rejects_unequal_guide_lengths():
    with pytest.raises(ValidationError, match="same length"):
        CasOffinderSearchInput(guides=["ACGTACGT", "ACGTACG"], reference_fasta="ref.fa")


def test_input_rejects_non_iupac_guide():
    with pytest.raises(ValidationError, match="non-IUPAC characters: X"):
        CasOffinderSearchInput(guides=["ACGTX"], reference_fasta="ref.fa")


def test_config_normalizes_pam():
    assert CasOffinderSearchConfig(pam=" nrg ").pam == "NRG"
    with pytest.raises(ValidationError, match="IUPAC DNA motif"):
        CasOffinderSearchConfig(pam="NGZ")


def test_run_rejects_missing_reference(tmp_path):
    inputs = CasOffinderSearchInput(guides=[_EMX1], reference_fasta=str(tmp_path / "absent.fa"))
    with pytest.raises(FileNotFoundError, match="reference_fasta not found"):
        run_cas_offinder_search(inputs, CasOffinderSearchConfig())


# ── Data model properties and export ─────────────────────────────────────────


def test_guide_result_counts_by_mismatches():
    result = CasOffinderGuideResult(
        guide=_EMX1, sites=[_site(), _site(start=301, mismatches=1), _site(start=501, mismatches=1)]
    )
    assert result.num_sites == 3
    assert result.count_by_mismatches() == {0: 1, 1: 2}


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    output = CasOffinderSearchOutput(results=[CasOffinderGuideResult(guide=_EMX1, sites=[_site()])])
    output.export(name="cas_offinder", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"cas_offinder.{file_format}")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_cas_offinder_finds_planted_sites_on_both_strands():
    """The on-target, 1-mismatch and minus-strand 2-mismatch sites are found with their coordinates."""
    result = run_cas_offinder_search(
        CasOffinderSearchInput(guides=[_EMX1], reference_fasta=str(_REFERENCE)), CasOffinderSearchConfig()
    )
    assert result.success and result.tool_id == "cas-offinder-search"
    sites = result.results[0].sites
    assert [(s.chromosome, s.start, s.end, s.strand, s.mismatches) for s in sites] == [
        ("synthetic_chr1", 101, 123, "+", 0),
        ("synthetic_chr1", 301, 323, "+", 1),
        ("synthetic_chr1", 451, 473, "-", 2),
    ]
    assert sites[0].site_sequence == _EMX1 + "TGG"
    assert sites[1].site_sequence[5] == "a"


@pytest.mark.uses_env
def test_cas_offinder_mismatch_limit_and_five_prime_pam():
    """max_mismatches=0 keeps only the on-target; a 5' TTTV PAM finds none of the NGG sites."""
    reference = str(_REFERENCE)
    exact = run_cas_offinder_search(
        CasOffinderSearchInput(guides=[_EMX1], reference_fasta=reference), CasOffinderSearchConfig(max_mismatches=0)
    )
    assert [s.start for s in exact.results[0].sites] == [101]
    cas12a = run_cas_offinder_search(
        CasOffinderSearchInput(guides=[_EMX1], reference_fasta=reference),
        CasOffinderSearchConfig(pam="TTTV", pam_side="five_prime", max_mismatches=2),
    )
    assert cas12a.success and cas12a.results[0].sites == []


@pytest.mark.benchmark("cas-offinder-search")
@pytest.mark.slow
@pytest.mark.uses_env
def test_cas_offinder_search_benchmark(request, tmp_path):
    """Benchmark cas-offinder-search with 50 guides against a 1 Mb synthetic reference (cold + warm)."""
    from tests.conftest import benchmark_twice, random_dna_sequences

    chromosome = random_dna_sequences(n=1, length=1_000_000, seed=0)[0]
    reference = tmp_path / "reference.fasta"
    reference.write_text(">bench_chr1\n" + chromosome + "\n")
    guides = [chromosome[i : i + 20] for i in range(10_000, 1_000_000, 19_800)][:50]
    inputs = CasOffinderSearchInput(guides=guides, reference_fasta=str(reference))
    result = benchmark_twice(
        request, "cas_offinder", lambda: run_cas_offinder_search(inputs, CasOffinderSearchConfig())
    )
    assert result.success and len(result.results) == 50
