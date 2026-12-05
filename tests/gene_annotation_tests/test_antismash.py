"""Tests for antiSMASH biosynthetic gene cluster region detection."""

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.databases.entries.antismash_databases import ARCHIVES, ENTRY
from proto_tools.tools import (
    AntismashCoreGene,
    AntismashKnownClusterHit,
    AntismashRegion,
    AntismashRegionsConfig,
    AntismashRegionsInput,
    AntismashRegionsOutput,
    AntismashSequenceResult,
    run_antismash_regions,
)
from proto_tools.tools.gene_annotation.antismash.antismash_regions import example_input
from proto_tools.utils.tool_io import MissingAssetError
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_export_output, validate_output


def _region(**overrides: object) -> AntismashRegion:
    fields: dict[str, object] = {
        "region_number": 1,
        "start": 1,
        "end": 10878,
        "products": ["terpene"],
        "contig_edge": True,
        "core_genes": [AntismashCoreGene(locus_tag="seq_0_4", start=5137, end=6165, strand="+")],
        "known_cluster_hits": [
            AntismashKnownClusterHit(
                accession="BGC0000649.3", description="carotenoid", cluster_type="terpene", similarity=100
            )
        ],
    }
    fields.update(overrides)
    return AntismashRegion(**fields)  # type: ignore[arg-type]


# ── Validation and configuration ─────────────────────────────────────────────


def test_input_normalizes_single_sequence():
    assert AntismashRegionsInput(sequences="acgt " * 250).sequences == ["ACGT" * 250]


def test_input_rejects_short_sequences():
    with pytest.raises(ValidationError, match="999 nt"):
        AntismashRegionsInput(sequences=["A" * 999])


def test_input_rejects_non_dna():
    with pytest.raises(ValidationError, match="non-DNA characters: U"):
        AntismashRegionsInput(sequences=["ACGU" * 300])


def test_remote_unsupported_only_for_local_database():
    assert AntismashRegionsConfig().remote_unsupported_reason("modal") is None
    reason = AntismashRegionsConfig(database="/data/antismash").remote_unsupported_reason("modal")
    assert reason is not None and "local directory" in reason


def test_local_database_missing_folders_raises(tmp_path):
    (tmp_path / "pfam").mkdir()
    with pytest.raises(MissingAssetError, match="knownclusterblast, clusterblast"):
        AntismashRegionsConfig(database=str(tmp_path)).resolved_database()


def test_unprovisioned_registry_database_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("PROTO_DATABASES_DIR", str(tmp_path))
    with pytest.raises(MissingAssetError, match="antismash-databases is not provisioned"):
        AntismashRegionsConfig().resolved_database()


def test_dataset_entry_pins_every_archive_and_unpacks_it():
    """Each archive is checksummed and unpacked into the folder antiSMASH reads, then removed last."""
    assert [d.filename for d in ENTRY.downloads] == list(ARCHIVES)
    assert all(d.sha256 and d.expected_bytes for d in ENTRY.downloads)
    assert ENTRY.total_download_bytes == sum(size for _, size, _, _ in ARCHIVES.values())
    unpack = [" ".join(step.command) for step in ENTRY.build.steps if step.description.startswith("Unpack")]
    for (filename, (_, _, _, directory)), script in zip(ARCHIVES.items(), unpack, strict=True):
        assert f"mkdir -p {directory} &&" in script and f" {filename} " in script
    assert "--prepare-data" in " ".join(ENTRY.build.steps[-2].command)
    assert ENTRY.build.steps[-1].command == ["rm", "-f", *ARCHIVES]


def test_example_input_is_the_two_streptomyces_clusters():
    sequences = example_input().sequences
    assert [len(s) for s in sequences] == [10878, 21283]


# ── Data models and export ───────────────────────────────────────────────────


def test_best_known_cluster_and_products():
    result = AntismashSequenceResult(sequence_id="seq_0", num_genes=8, regions=[_region()])
    assert result.products == ["terpene"]
    best = result.regions[0].best_known_cluster
    assert best is not None and best.accession == "BGC0000649.3"
    assert _region(known_cluster_hits=[]).best_known_cluster is None


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    output = AntismashRegionsOutput(
        results=[AntismashSequenceResult(sequence_id="seq_0", num_genes=8, regions=[_region()])]
    )
    output.export(name="antismash", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"antismash.{file_format}")


def test_setup_installs_the_pinned_antismash():
    setup = (Path(__file__).parents[2] / "proto_tools/tools/gene_annotation/antismash/standalone/setup.sh").read_text()
    assert re.search(r'"antismash=8\.0\.4"', setup)
    assert "mounted_at_runtime" in setup


# ---------------------------------------------------------------------------
# Integration tests (need the provisioned antismash-databases dataset)
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_antismash_finds_carotenoid_and_actinorhodin_clusters():
    """The S. griseus carotenoid cluster is a terpene region, the actinorhodin cluster a T2PKS, each matching itself in MIBiG."""
    result = run_antismash_regions(example_input(), AntismashRegionsConfig())
    assert result.success and result.tool_id == "antismash-regions"
    carotenoid, actinorhodin = result.results
    assert carotenoid.products == ["terpene"]
    assert [g.locus_tag for g in carotenoid.regions[0].core_genes] == ["seq_0_2", "seq_0_4", "seq_0_8"]
    best = carotenoid.regions[0].best_known_cluster
    assert best is not None and best.accession.startswith("BGC0000649") and best.similarity == 100
    assert actinorhodin.products == ["T2PKS"]
    best = actinorhodin.regions[0].best_known_cluster
    assert best is not None and best.accession.startswith("BGC0000194")


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.benchmark("antismash-regions")
@pytest.mark.slow
def test_antismash_regions_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark antismash-regions: the two Streptomyces example clusters with KnownClusterBlast (cold + warm)."""
    inputs = example_input()
    config = AntismashRegionsConfig()

    result = benchmark_twice(request, "antismash", lambda: run_antismash_regions(inputs, config))
    validate_output(result)

    assert result.tool_id == "antismash-regions"
    assert len(result.results) == len(inputs.sequences)
    assert all(r.regions for r in result.results)
