"""Tests for CRISPRCasTyper locus detection."""

import pytest

from proto_tools.tools.gene_annotation.cctyper import CCTyperLociConfig, CCTyperLociInput, run_cctyper_loci
from proto_tools.tools.gene_annotation.cctyper.cctyper_loci import example_input
from tests.tool_infra_tests.test_export_functionality import validate_output

# ── Validation ────────────────────────────────────────────────────────────────


def test_cctyper_input_normalizes_single_sequence():
    assert CCTyperLociInput(sequences="acg t\nn").sequences == ["ACGTN"]


def test_cctyper_input_rejects_non_dna():
    with pytest.raises(ValueError, match="non-DNA characters: X"):
        CCTyperLociInput(sequences=["ACGX"])


def test_cctyper_single_mode_rejects_short_sequences():
    with pytest.raises(ValueError, match="needs sequences of >= 20,000 nt"):
        run_cctyper_loci(CCTyperLociInput(sequences=["ACGT" * 100]), CCTyperLociConfig(prodigal_mode="single"))


def test_cctyper_dispatch_payload_and_parsing(monkeypatch):
    import proto_tools.tools.gene_annotation.cctyper.cctyper_loci as module

    captured = {}
    operon = {
        "operon_id": "seq_0@1",
        "start": 569,
        "end": 10000,
        "prediction": "I-E",
        "best_types": ["I-E"],
        "best_score": 28.0,
        "complete_interference": ["100%"],
        "complete_adaptation": ["100%"],
        "strand_interference": -1,
        "strand_adaptation": None,
        "putative": False,
        "genes": [],
    }

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {
            "results": [
                {
                    "sequence_id": "seq_0",
                    "num_genes": 12,
                    "loci": [],
                    "cas_operons": [
                        operon,
                        {**operon, "operon_id": "seq_0@2", "prediction": "False", "putative": True},
                    ],
                    "crispr_arrays": [],
                }
            ],
            "cctyper_version": "1.9.0",
            "repeat_search_backend": "myers",
        }

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    result = run_cctyper_loci(CCTyperLociInput(sequences=["ACGT"]), CCTyperLociConfig(circular=True))

    assert captured["toolkit"] == "cctyper"
    assert captured["payload"]["sequence_ids"] == ["seq_0"]
    assert captured["payload"]["circular"] is True
    assert captured["payload"]["prodigal_mode"] == "meta"
    assert result.results[0].subtypes == ["I-E"]
    assert result.metadata["cctyper_version"] == "1.9.0"


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_cctyper_types_the_ecoli_k12_cas_locus_as_i_e():
    """The E. coli K-12 cas locus is a I-E locus with its array; the hsd RM locus has no CRISPR-Cas system."""
    result = run_cctyper_loci(example_input(), CCTyperLociConfig())

    validate_output(result)
    assert result.success and result.tool_id == "cctyper-loci"
    cas, hsd = result.results
    assert [locus.prediction for locus in cas.loci] == ["I-E"]
    assert cas.subtypes == ["I-E"]
    genes = {gene.hmm.split("_")[0] for gene in cas.cas_operons[0].genes}
    assert {"Cas1", "Cas2", "Cas3", "Cse1", "Cse2gr11"} <= genes
    array = cas.crispr_arrays[0]
    assert array.consensus_repeat == "CGGTTTATCCCCGCTGGCGCGGGGAACTC"
    assert array.subtype == "I-E" and array.trusted
    assert len(array.spacers) == array.num_repeats - 1
    assert hsd.loci == [] and hsd.cas_operons == [] and hsd.crispr_arrays == []


@pytest.mark.uses_env
def test_cctyper_finds_an_array_without_cas_genes():
    """A Cas-free fragment with the E. coli I-E array (first 600 nt of the locus) still gets array detection."""
    fragment = example_input().sequences[0][:600]
    result = run_cctyper_loci(CCTyperLociInput(sequences=[fragment]), CCTyperLociConfig())

    (seq,) = result.results
    assert seq.cas_operons == [] and seq.loci == []
    assert [a.consensus_repeat for a in seq.crispr_arrays] == ["CGGTTTATCCCCGCTGGCGCGGGGAACTC"]
    assert seq.crispr_arrays[0].subtype == "I-E"


@pytest.mark.benchmark("cctyper-loci")
@pytest.mark.slow
@pytest.mark.uses_env
def test_cctyper_loci_benchmark(request):
    """Benchmark cctyper-loci on the two E. coli K-12 loci plus eight 20 kb random backgrounds (cold + warm)."""
    from tests.conftest import benchmark_twice, random_dna_sequences

    sequences = example_input().sequences + random_dna_sequences(n=8, length=20_000, seed=0)
    inputs = CCTyperLociInput(sequences=sequences)
    result = benchmark_twice(request, "cctyper", lambda: run_cctyper_loci(inputs, CCTyperLociConfig()))
    assert result.success and len(result.results) == 10
    assert result.results[0].subtypes == ["I-E"]
