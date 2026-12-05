"""Tests for the Infernal cmscan and cmsearch tools."""

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    InfernalCmscanConfig,
    InfernalCmscanInput,
    InfernalCmsearchConfig,
    InfernalCmsearchInput,
    InfernalHit,
    InfernalSequenceResult,
    run_infernal_cmscan,
    run_infernal_cmsearch,
)
from proto_tools.tools.gene_annotation.infernal.infernal_cmscan import InfernalCmscanOutput
from proto_tools.tools.gene_annotation.infernal.shared_data_models import (
    BUNDLED_CM_DATABASES,
    build_dispatch_payload,
)
from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests.test_export_functionality import validate_export_output, validate_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/gene_annotation/infernal/standalone"

# Escherichia coli tRNA-Phe (pheV), Rfam RF00005.
_TRNA_PHE = "GCCCGGATAGCTCAGTCGGTAGAGCAGGGGATTGAAAATCCCCGTGTCCTTGGTTCGATTCCGAGTCCGGGCACCA"


def _hit(**overrides: object) -> InfernalHit:
    fields: dict[str, object] = {
        "model_name": "tRNA",
        "model_accession": "RF00005",
        "sequence_id": "seq_0",
        "model_from": 1,
        "model_to": 71,
        "seq_from": 1,
        "seq_to": 76,
        "strand": "+",
        "truncated": "no",
        "pipeline_pass": 1,
        "gc": 0.6,
        "bias": 0.0,
        "score": 80.0,
        "evalue": 1e-20,
        "included": True,
        "description": "tRNA",
    }
    fields.update(overrides)
    return InfernalHit(**fields)  # type: ignore[arg-type]


# ── Input and config validation ──────────────────────────────────────────────


def test_input_normalizes_single_rna_sequence():
    inputs = InfernalCmscanInput(sequences="gcc cgg\nauag")
    assert inputs.sequences == ["GCCCGGAUAG"]


def test_input_rejects_non_nucleotide_characters():
    with pytest.raises(ValidationError, match="non-nucleotide characters: EQ"):
        InfernalCmscanInput(sequences=["ACGTQE"])


def test_input_rejects_empty_sequence():
    with pytest.raises(ValidationError, match="sequence 1 is empty"):
        InfernalCmscanInput(sequences=["ACGT", "  "])


def test_config_rejects_nohmmonly_with_hmmonly():
    with pytest.raises(ValidationError, match="nohmmonly"):
        InfernalCmscanConfig(pipeline="hmmonly", nohmmonly=True)


def test_config_rejects_score_threshold_with_bit_cutoffs():
    with pytest.raises(ValidationError, match="score_threshold cannot be combined"):
        InfernalCmsearchConfig(bit_cutoffs="gathering", score_threshold=20.0)


def test_remote_unsupported_only_for_local_cm_files():
    assert InfernalCmscanConfig().remote_unsupported_reason("modal") is None
    reason = InfernalCmscanConfig(cm_database="/data/my.cm").remote_unsupported_reason("modal")
    assert reason is not None and "local file" in reason


def test_dispatch_payload_rejects_missing_cm_file(tmp_path):
    config = InfernalCmsearchConfig(cm_database=str(tmp_path / "absent.cm"))
    with pytest.raises(FileNotFoundError, match="neither 'rfam' nor an existing CM file"):
        build_dispatch_payload("cmsearch", ["ACGU"], config)


def test_dispatch_payload_resolves_cm_path_and_labels_sequences(tmp_path):
    cm = tmp_path / "family.cm"
    cm.write_text("INFERNAL1/a\n")
    payload = build_dispatch_payload("cmsearch", ["ACGU", "GGCC"], InfernalCmsearchConfig(cm_database=str(cm)))
    assert payload["cm_database"] == str(cm.resolve())
    assert payload["sequence_ids"] == ["seq_0", "seq_1"]


def test_bundled_databases_match_worker_and_setup():
    """Every bundled name the config accepts is mapped by run.py and provisioned by setup.sh."""
    tree = ast.parse((_STANDALONE / "run.py").read_text())
    worker_names = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_BUNDLED_CM_DATABASES" for t in node.targets)
    )
    assert set(worker_names) == set(BUNDLED_CM_DATABASES)
    setup = (_STANDALONE / "setup.sh").read_text()
    for filename in worker_names.values():
        assert f"{filename}.gz" in setup
        assert f'bin/cmpress" "$WEIGHTS_DIR/{filename}"' in setup


# ── Data model properties and export ─────────────────────────────────────────


def test_sequence_result_top_hit():
    best, worse = _hit(evalue=1e-20), _hit(model_name="tRNA-Sec", evalue=1e-3)
    assert InfernalSequenceResult(sequence_id="seq_0", hits=[best, worse]).top_hit == best
    assert InfernalSequenceResult(sequence_id="seq_1").top_hit is None


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    output = InfernalCmscanOutput(
        results=[
            InfernalSequenceResult(sequence_id="seq_0", hits=[_hit()]),
            InfernalSequenceResult(sequence_id="seq_1"),
        ]
    )
    output.export(name="infernal", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"infernal.{file_format}")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_infernal_cmscan_finds_trna_with_gathering_cutoffs():
    """The E. coli tRNA-Phe is an RF00005 member above the Rfam GA cutoff; a shuffled control has no hit."""
    control = "ACGT" * 19
    result = run_infernal_cmscan(
        InfernalCmscanInput(sequences=[_TRNA_PHE, control]), InfernalCmscanConfig(bit_cutoffs="gathering")
    )
    assert result.success and result.tool_id == "infernal-cmscan"
    trna, background = result.results
    assert trna.top_hit is not None
    assert trna.top_hit.model_accession == "RF00005"
    assert trna.top_hit.strand == "+" and trna.top_hit.included
    assert background.hits == []


@pytest.mark.uses_env
def test_infernal_cmsearch_matches_cmscan_coordinates():
    """Searching with all of Rfam (cmsearch) and scanning against it (cmscan) agree on the tRNA hit."""
    scan = run_infernal_cmscan(
        InfernalCmscanInput(sequences=[_TRNA_PHE]), InfernalCmscanConfig(bit_cutoffs="gathering")
    )
    search = run_infernal_cmsearch(
        InfernalCmsearchInput(sequences=[_TRNA_PHE]), InfernalCmsearchConfig(bit_cutoffs="gathering")
    )
    assert search.success and search.tool_id == "infernal-cmsearch"
    scan_hit, search_hit = scan.results[0].top_hit, search.results[0].top_hit
    assert scan_hit is not None and search_hit is not None
    assert (search_hit.model_accession, search_hit.seq_from, search_hit.seq_to) == (
        scan_hit.model_accession,
        scan_hit.seq_from,
        scan_hit.seq_to,
    )
    assert search_hit.score == pytest.approx(scan_hit.score, abs=0.1)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.benchmark("infernal-cmscan")
@pytest.mark.slow
def test_infernal_cmscan_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark infernal-cmscan: the tRNA-Phe plus 63 random 1 kb DNA sequences against all of Rfam (cold + warm)."""
    sequences = [_TRNA_PHE, *random_dna_sequences(n=63, length=1000, seed=0)]
    inputs = InfernalCmscanInput(sequences=sequences)
    config = InfernalCmscanConfig(bit_cutoffs="gathering")

    result = benchmark_twice(request, "infernal", lambda: run_infernal_cmscan(inputs, config))
    validate_output(result)

    assert result.tool_id == "infernal-cmscan"
    assert len(result.results) == len(sequences)
    assert result.results[0].top_hit is not None
    assert result.results[0].top_hit.model_accession == "RF00005"


@pytest.mark.benchmark("infernal-cmsearch")
@pytest.mark.slow
def test_infernal_cmsearch_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark infernal-cmsearch: all of Rfam searched against the tRNA-Phe plus 63 random 1 kb DNA sequences (cold + warm)."""
    sequences = [_TRNA_PHE, *random_dna_sequences(n=63, length=1000, seed=0)]
    inputs = InfernalCmsearchInput(sequences=sequences)
    config = InfernalCmsearchConfig(bit_cutoffs="gathering")

    result = benchmark_twice(request, "infernal", lambda: run_infernal_cmsearch(inputs, config))
    validate_output(result)

    assert result.tool_id == "infernal-cmsearch"
    assert len(result.results) == len(sequences)
    assert result.results[0].top_hit is not None
    assert result.results[0].top_hit.model_accession == "RF00005"
