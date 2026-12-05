"""Tests for the SPURS ΔΔG tool."""

import csv
import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest

from proto_tools.entities.structures import Structure
from proto_tools.tools import (
    SPURSDdgConfig,
    SPURSDdgInput,
    SPURSDdgOutput,
    SPURSMutation,
    SPURSResult,
    run_spurs_ddg,
)
from proto_tools.tools.protein_property.spurs.spurs_ddg import resolve_chain_id
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_REPO = Path(__file__).resolve().parents[2]
_STANDALONE_DIR = _REPO / "proto_tools" / "tools" / "protein_property" / "spurs" / "standalone"
# A 65-residue ESMFold prediction (chain A, residues 1-65) and a two-chain complex.
_EXAMPLE_PDB = _REPO / "proto_tools" / "tools" / "inverse_folding" / "example_input_fixture.pdb"
_COMPLEX_PDB = _REPO / "tests" / "dummy_data" / "protein_dna_complex.pdb"


@pytest.fixture
def standalone_module(monkeypatch):
    """Load the standalone ``inference.py`` with the shared helpers real workers use."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("_spurs_si_for_tests", _STANDALONE_DIR / "inference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _atom(serial: int, name: str, resname: str, chain: str, resnum: str) -> str:
    """One PDB ATOM record; ``resnum`` is the 5-column residue number plus insertion code."""
    return f"ATOM  {serial:5d} {name:<4} {resname} {chain}{resnum:>5}   {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00"


# ── Validation ────────────────────────────────────────────────────────────────


def test_spurs_input_normalizes_single_path():
    """A bare file path becomes a one-element list of structures."""
    inputs = SPURSDdgInput(structures=str(_EXAMPLE_PDB))
    assert len(inputs.structures) == 1
    assert inputs.structures[0].get_chain_ids() == ["A"]


def test_spurs_chain_defaults_to_first_protein_chain():
    """With no chain_id the first protein chain is used, and an unknown chain is rejected."""
    structure = Structure.from_file(str(_COMPLEX_PDB))
    types = structure.get_chain_types()
    first_protein = next(cid for cid, kind in types.items() if kind == "protein")
    assert resolve_chain_id(structure, None) == first_protein
    with pytest.raises(ValueError, match="not in structure"):
        resolve_chain_id(structure, "Q")


def test_spurs_config_remote_rejects_local_checkpoint(tmp_path):
    """A custom checkpoint path cannot reach a remote worker; the bundled name can."""
    assert SPURSDdgConfig().remote_unsupported_reason("modal") is None
    reason = SPURSDdgConfig(model_checkpoint=str(tmp_path / "run")).remote_unsupported_reason("modal")
    assert reason is not None and "local directory" in reason


def test_spurs_export_csv(tmp_path):
    """CSV export writes one row per (structure, mutation)."""
    mutation = SPURSMutation(mutation="S2A", residue_number="2", sequence_index=2, wildtype="S", mutant="A", ddg=-0.25)
    output = SPURSDdgOutput(results=[SPURSResult(chain_id="A", sequence="MS", mutations=[mutation])])
    output.export("ddg", export_path=tmp_path, file_format="csv")
    rows = list(csv.DictReader((tmp_path / "ddg.csv").open()))
    assert rows == [
        {
            "structure_index": "0",
            "chain_id": "A",
            "mutation": "S2A",
            "residue_number": "2",
            "sequence_index": "2",
            "wildtype": "S",
            "mutant": "A",
            "ddg": "-0.25",
        }
    ]


# ── Worker ────────────────────────────────────────────────────────────────────


def test_spurs_setup_downloads_every_bundled_checkpoint(standalone_module):
    """setup.sh fetches each bundled checkpoint file the worker resolves names to."""
    setup = (_STANDALONE_DIR / "setup.sh").read_text()
    for filename in standalone_module._BUNDLED_CHECKPOINTS.values():
        assert re.search(rf"\$\{{WEIGHTS_DIR\}}/{re.escape(filename)}", setup), filename


def test_spurs_worker_rejects_missing_custom_checkpoint(standalone_module, tmp_path):
    """An unknown name that is not a file fails with a clear error instead of loading anything."""
    with pytest.raises(FileNotFoundError, match="neither a bundled name"):
        standalone_module._resolve_checkpoint(str(tmp_path / "missing_run"))


def test_spurs_parser_keys_follow_upstream_gaps_and_insertion_codes(standalone_module, tmp_path):
    """Residue 3 is missing (a gap slot) and 4A follows 4; chain B and HETATM waters are ignored."""
    lines = [
        _atom(1, "CA", "MET", "A", "1"),
        _atom(2, "CA", "SER", "A", "2"),
        _atom(3, "CA", "GLY", "A", "4"),
        _atom(4, "CA", "ALA", "A", "4A"),
        _atom(5, "CA", "LYS", "B", "9"),
        "HETATM    6  O   HOH A 100       0.000   0.000   0.000  1.00  0.00",
    ]
    pdb = tmp_path / "toy.pdb"
    pdb.write_text("\n".join(lines) + "\nEND\n")
    assert standalone_module.parser_residue_keys(str(pdb), "A") == ["1", "2", None, "4", "4A"]


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_gpu
def test_spurs_ddg_basic_execution():
    """The example structure gets all 19 x 65 substitutions with finite ΔΔG in structure numbering."""
    result = run_spurs_ddg(SPURSDdgInput(structures=[str(_EXAMPLE_PDB)]), SPURSDdgConfig())
    assert result.success
    assert result.tool_id == "spurs-ddg"
    scan = result.results[0]
    assert scan.chain_id == "A"
    assert len(scan.sequence) == 65
    assert len(scan.mutations) == 65 * 19
    first = scan.mutations[0]
    assert first.sequence_index == 1 and first.residue_number == "1" and first.wildtype == scan.sequence[0]
    assert all(m.mutant != m.wildtype and math.isfinite(m.ddg) for m in scan.mutations)
    assert all(abs(m.ddg) < 20 for m in scan.mutations)
    # Most random substitutions destabilize a folded domain (positive ΔΔG in this convention).
    assert sum(m.ddg > 0 for m in scan.mutations) > len(scan.mutations) / 2


@pytest.mark.uses_gpu
def test_spurs_ddg_cpu_matches_gpu():
    """CPU and GPU inference agree to float tolerance."""
    inputs = SPURSDdgInput(structures=[str(_EXAMPLE_PDB)])
    gpu = run_spurs_ddg(inputs, SPURSDdgConfig())
    cpu = run_spurs_ddg(inputs, SPURSDdgConfig(device="cpu"))
    diffs = [abs(a.ddg - b.ddg) for a, b in zip(gpu.results[0].mutations, cpu.results[0].mutations, strict=True)]
    assert max(diffs) < 1e-2


@pytest.mark.uses_gpu
def test_spurs_ddg_rejects_chain_with_missing_residues(tmp_path):
    """A numbering gap in the chain is refused with a clear error instead of shifting the scan."""
    lines = [
        line
        for line in _EXAMPLE_PDB.read_text().splitlines()
        if not (line.startswith("ATOM") and line[22:26].strip() == "30")
    ]
    gapped = tmp_path / "gapped.pdb"
    gapped.write_text("\n".join(lines) + "\n")
    with pytest.raises(Exception) as caught:
        run_spurs_ddg(SPURSDdgInput(structures=[str(gapped)]), SPURSDdgConfig())
    # A worker failure surfaces as CalledProcessError with the worker's message in its stderr tail.
    assert "missing or non-standard residues" in f"{caught.value} {getattr(caught.value, 'stderr', '')}"


@pytest.mark.benchmark("spurs-ddg")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_spurs_ddg_benchmark(request):
    """Benchmark spurs-ddg on 10 site-saturation scans of a 65-residue structure (cold + warm)."""
    inputs = SPURSDdgInput(structures=[str(_EXAMPLE_PDB)] * 10)
    config = SPURSDdgConfig()

    result = benchmark_twice(request, "spurs", lambda: run_spurs_ddg(inputs, config))
    validate_output(result)
    assert result.tool_id == "spurs-ddg"
    assert len(result.results) == 10
