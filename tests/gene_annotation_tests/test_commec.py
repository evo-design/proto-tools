"""Tests for the Common Mechanism (commec) screening tool."""

import pytest
from pydantic import ValidationError

from proto_tools.databases.entries.commec_databases import COMPONENTS, ENTRY
from proto_tools.tools import (
    CommecHit,
    CommecScreenConfig,
    CommecScreenInput,
    CommecScreenOutput,
    CommecSequenceResult,
    run_commec_screen,
)
from proto_tools.tools.gene_annotation.commec.commec_screen import example_input
from proto_tools.utils.tool_io import MissingAssetError
from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests.test_export_functionality import validate_export_output, validate_output


def _result(screen_status: str, **overrides: object) -> CommecSequenceResult:
    fields: dict[str, object] = {
        "sequence_id": "seq_0",
        "length": 717,
        "screen_status": screen_status,
        "biorisk": "Pass",
        "protein_taxonomy": "Pass",
        "nucleotide_taxonomy": "Pass",
        "low_concern": "-",
        "rationale": "No regions of concern",
    }
    fields.update(overrides)
    return CommecSequenceResult(**fields)  # type: ignore[arg-type]


# ── Validation and configuration ─────────────────────────────────────────────


def test_input_normalizes_single_sequence():
    assert CommecScreenInput(sequences="acg tu").sequences == ["ACGTU"]


def test_input_rejects_protein_letters():
    with pytest.raises(ValidationError, match="non-nucleotide characters: EFLQ"):
        CommecScreenInput(sequences=["MQLEF"])


def test_remote_unsupported_only_for_local_database():
    assert CommecScreenConfig().remote_unsupported_reason("modal") is None
    reason = CommecScreenConfig(database="/data/commec").remote_unsupported_reason("modal")
    assert reason is not None and "local directory" in reason


def test_local_database_missing_components_raises(tmp_path):
    (tmp_path / "biorisk").mkdir()
    with pytest.raises(MissingAssetError, match="best_match, low_concern, control_lists"):
        CommecScreenConfig(database=str(tmp_path)).resolved_database()


def test_unprovisioned_registry_database_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("PROTO_DATABASES_DIR", str(tmp_path))
    with pytest.raises(MissingAssetError, match="commec-databases is not provisioned"):
        CommecScreenConfig().resolved_database()


def test_dataset_entry_is_complete_after_every_component_extracts():
    """Each component is downloaded with its checksum, and its manifest marks the dataset provisioned."""
    assert [d.filename for d in ENTRY.downloads] == [f"{c}.tar.zst" for c in COMPONENTS]
    assert all(d.sha256 and d.expected_bytes for d in ENTRY.downloads)
    assert ENTRY.build.output_files == [f"{c}/manifest.json" for c in COMPONENTS]
    assert ENTRY.total_download_bytes == sum(size for _, size, _ in COMPONENTS.values())


# ── Data models and export ───────────────────────────────────────────────────


def test_flagged_and_passed_properties():
    assert _result("Flag").flagged and not _result("Flag").passed
    assert not _result("Flag (Cleared)").flagged
    assert _result("Pass (Skipped Taxonomy)").passed
    output = CommecScreenOutput(results=[_result("Flag"), _result("Pass", sequence_id="seq_1")])
    assert output.num_flagged == 1


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    hit = CommecHit(name="toxin", status="Flag", step="Biorisk Search", query_start=1, query_end=90, e_value=1e-30)
    output = CommecScreenOutput(results=[_result("Flag", hits=[hit])])
    output.export(name="commec", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"commec.{file_format}")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_commec_biorisk_prescreen_passes_gfp():
    """GFP carries no toxin or virulence-factor domain, so the biorisk-only screen passes it."""
    result = run_commec_screen(example_input(), CommecScreenConfig(skip_taxonomy_search=True))
    assert result.success and result.tool_id == "commec-screen"
    gfp = result.results[0]
    assert gfp.biorisk == "Pass"
    assert gfp.screen_status == "Pass (Skipped Taxonomy)"


@pytest.mark.uses_env
@pytest.mark.slow
def test_commec_full_screen_does_not_flag_gfp():
    """The full screen (biorisk, BLASTX/BLASTN best match, low concern) does not flag the GFP reporter."""
    result = run_commec_screen(example_input(), CommecScreenConfig())
    assert result.success
    gfp = result.results[0]
    assert not gfp.flagged
    assert gfp.protein_taxonomy != "-"


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.benchmark("commec-screen")
@pytest.mark.slow
def test_commec_screen_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark commec-screen: biorisk pre-screen of the GFP CDS plus 31 random 1 kb DNA sequences (cold + warm)."""
    sequences = [*example_input().sequences, *random_dna_sequences(n=31, length=1000, seed=0)]
    inputs = CommecScreenInput(sequences=sequences)
    config = CommecScreenConfig(skip_taxonomy_search=True)

    result = benchmark_twice(request, "commec", lambda: run_commec_screen(inputs, config))
    validate_output(result)

    assert result.tool_id == "commec-screen"
    assert len(result.results) == len(sequences)
    assert all(r.biorisk == "Pass" for r in result.results)
