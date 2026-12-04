"""Tests for the DefenseFinder defense-system detection tool."""

import ast
import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    DefenseFinderSequenceResult,
    DefenseFinderSystemsConfig,
    DefenseFinderSystemsInput,
    DefenseFinderSystemsOutput,
    DefenseGene,
    DefenseSystem,
    run_defensefinder_systems,
)
from proto_tools.tools.gene_annotation.defensefinder.defensefinder_systems import example_input
from tests.tool_infra_tests.test_export_functionality import validate_export_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/gene_annotation/defensefinder/standalone"


def _gene(start: int, end: int, **overrides: object) -> DefenseGene:
    fields: dict[str, object] = {
        "protein_id": "seq_0_1",
        "gene_name": "Cas3",
        "sys_id": "seq_0_CAS_Class1-Subtype-I-E_1",
        "position": 1,
        "start": start,
        "end": end,
        "strand": "-",
        "i_evalue": 1e-100,
        "score": 400.0,
        "profile_coverage": 0.9,
        "sequence_coverage": 0.95,
        "hit_status": "mandatory",
    }
    fields.update(overrides)
    return DefenseGene(**fields)  # type: ignore[arg-type]


# ── Validation ───────────────────────────────────────────────────────────────


def test_input_normalizes_single_sequence():
    assert DefenseFinderSystemsInput(sequences="acg t\nn").sequences == ["ACGTN"]


def test_input_rejects_non_dna_characters():
    with pytest.raises(ValidationError, match="non-DNA characters: U"):
        DefenseFinderSystemsInput(sequences=["ACGU"])


def test_example_input_reads_both_loci():
    assert [len(s) for s in example_input().sequences] == [10_000, 8_000]


def test_setup_installs_every_model_package():
    """The model packages run.py requires are the ones setup.sh downloads, at the pinned version."""
    tree = ast.parse((_STANDALONE / "run.py").read_text())
    packages = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "MODEL_PACKAGES" for t in node.targets)
    )
    setup = (_STANDALONE / "setup.sh").read_text()
    for name, version in packages.items():
        assert f'"{name}|' in setup
        assert f"/{name}/tar.gz/refs/tags/{version}" in setup


# ── Data models and export ───────────────────────────────────────────────────


def test_system_span_handles_reversed_coordinates():
    system = DefenseSystem(
        sys_id="s",
        type="Cas",
        subtype="CAS_Class1-Subtype-I-E",
        activity="Defense",
        genes=[_gene(900, 100), _gene(1200, 2000)],
    )
    assert (system.start, system.end) == (100, 2000)


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    system = DefenseSystem(
        sys_id="s", type="Cas", subtype="CAS_Class1-Subtype-I-E", activity="Defense", genes=[_gene(1, 99)]
    )
    output = DefenseFinderSystemsOutput(
        results=[DefenseFinderSequenceResult(sequence_id="seq_0", num_proteins=3, systems=[system])]
    )
    output.export(name="defensefinder", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"defensefinder.{file_format}")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_defensefinder_finds_ecoli_cas_and_rm_systems():
    """The E. coli K-12 cas locus is typed CRISPR-Cas I-E and the hsdRMS locus an N6 type I RM system."""
    result = run_defensefinder_systems(example_input(), DefenseFinderSystemsConfig())
    assert result.success and result.tool_id == "defensefinder-systems"
    cas, rm = result.results
    assert "CAS_Class1-Subtype-I-E" in cas.subtypes
    assert rm.subtypes == ["N6_RM_Type_I"]
    cas_system = next(s for s in cas.systems if s.subtype == "CAS_Class1-Subtype-I-E")
    # Every gene of the K-12 cas operon (cas2 at 569 to cas3 at 9219 in this window) is on the minus strand.
    assert all(g.strand == "-" for g in cas_system.genes)
    assert cas_system.end <= 10_000


@pytest.mark.uses_env
def test_defensefinder_reports_no_system_without_defense_genes():
    """Random DNA has no defense genes, so no system is called; an adaptation module alone suffices for I-E."""
    rng = random.Random(0)
    background = "".join(rng.choice("ACGT") for _ in range(5_000))
    adaptation_only = example_input().sequences[0][:2_000]  # cas2 and cas1 only
    result = run_defensefinder_systems(
        DefenseFinderSystemsInput(sequences=[background, adaptation_only]), DefenseFinderSystemsConfig()
    )
    assert result.success
    assert result.results[0].systems == []
    # CasFinder's I-E model accepts cas1 + cas2 without the effector genes.
    assert result.results[1].subtypes == ["CAS_Class1-Subtype-I-E"]


@pytest.mark.benchmark("defensefinder-systems")
@pytest.mark.slow
@pytest.mark.uses_env
def test_defensefinder_systems_benchmark(request):
    """Benchmark defensefinder-systems on the two E. coli K-12 loci plus eight 20 kb random backgrounds (cold + warm)."""
    from tests.conftest import benchmark_twice, random_dna_sequences

    sequences = example_input().sequences + random_dna_sequences(n=8, length=20_000, seed=0)
    inputs = DefenseFinderSystemsInput(sequences=sequences)
    result = benchmark_twice(
        request, "defensefinder", lambda: run_defensefinder_systems(inputs, DefenseFinderSystemsConfig())
    )
    assert result.success and len(result.results) == 10
    assert "CAS_Class1-Subtype-I-E" in result.results[0].subtypes
