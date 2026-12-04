"""Tests for the ImmuneBuilder (ABodyBuilder2, NanoBodyBuilder2) toolkit.

Validation and result wrapping run without ImmuneBuilder by mocking the worker dispatch. The
execution tests are marked ``uses_env``; they build the immunebuilder env, which downloads the
ImmuneBuilder weights.
"""

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.entities.antibody import Antibody
from proto_tools.tools import (
    ABodyBuilder2Config,
    ABodyBuilder2Input,
    NanoBodyBuilder2Config,
    NanoBodyBuilder2Input,
    run_abodybuilder2_prediction,
    run_nanobodybuilder2_prediction,
)
from proto_tools.tools.structure_prediction.immunebuilder.abodybuilder2 import example_input as antibody_example
from proto_tools.tools.structure_prediction.immunebuilder.nanobodybuilder2 import example_input as nanobody_example
from proto_tools.utils import ToolInstance
from tests.conftest import benchmark_twice

# The standalone inference.py imports the worker-injected ``standalone_helpers`` package, which
# only sits on sys.path inside a tool venv. Add its source dir so the worker can be imported.
sys.path.insert(0, str(Path(next(iter(_shs.__path__)))))
_inference = importlib.import_module("proto_tools.tools.structure_prediction.immunebuilder.standalone.inference")

# ── Constants ────────────────────────────────────────────────────────────────

_TRASTUZUMAB = antibody_example().antibodies[0]
_NANOBODY = nanobody_example().antibodies[0]

# Two residues of a minimal PDB, enough for Structure to parse.
_PDB = (
    "ATOM      1  N   GLU H   1      11.104   6.134  -6.504  1.00  0.50           N\n"
    "ATOM      2  CA  GLU H   1      11.639   6.071  -5.147  1.00  0.50           C\n"
    "ATOM      3  C   GLU H   1      13.155   5.940  -5.170  1.00  0.50           C\n"
    "ATOM      4  N   VAL H   2      13.697   5.316  -4.130  1.00  1.50           N\n"
    "ATOM      5  CA  VAL H   2      15.142   5.130  -3.970  1.00  1.50           C\n"
    "ATOM      6  C   VAL H   2      15.700   4.000  -4.800  1.00  1.50           C\n"
    "END\n"
)


@pytest.fixture
def mock_dispatch(monkeypatch):
    """Install a mock ToolInstance.dispatch that records payloads and returns a fixed result."""

    def _install(return_value: dict[str, Any]) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []

        def _mock(_toolkit, payload, **kwargs):
            calls.append(payload)
            return return_value

        monkeypatch.setattr(ToolInstance, "dispatch", staticmethod(_mock))
        return calls

    return _install


# ── Input and config validation ──────────────────────────────────────────────


def test_abodybuilder2_requires_both_chains():
    """A lone heavy chain is pointed at NanoBodyBuilder2."""
    with pytest.raises(ValueError, match="nanobodybuilder2"):
        ABodyBuilder2Input(antibodies=[Antibody(heavy_chain=_TRASTUZUMAB.heavy_chain)])


def test_nanobodybuilder2_rejects_light_chains():
    """A paired antibody is pointed at ABodyBuilder2."""
    with pytest.raises(ValueError, match="abodybuilder2"):
        NanoBodyBuilder2Input(antibodies=[_TRASTUZUMAB])


def test_input_rejects_non_standard_residues():
    """Gaps and unknown residues are rejected before numbering."""
    with pytest.raises(ValueError, match="non-standard"):
        NanoBodyBuilder2Input(antibodies=[Antibody(heavy_chain="QVQL-VESG")])


def test_input_single_antibody_normalizes_to_list():
    """A single Antibody becomes a one-element list."""
    assert len(NanoBodyBuilder2Input(antibodies=_NANOBODY).antibodies) == 1


def test_config_rejects_unknown_numbering_scheme():
    """Only the schemes ImmuneBuilder can write are accepted."""
    with pytest.raises(ValueError):
        ABodyBuilder2Config(numbering_scheme="honegger")


# ── Worker contract (mocked) ─────────────────────────────────────────────────


def test_prediction_wraps_pdb_and_error_metrics(mock_dispatch, tmp_path):
    """Each record becomes a Structure whose metrics summarize the per-residue errors."""
    calls = mock_dispatch({"results": [{"pdb": _PDB, "residue_errors": [0.5, 1.5]}]})

    result = run_nanobodybuilder2_prediction(
        NanoBodyBuilder2Input(antibodies=[_NANOBODY]), NanoBodyBuilder2Config(numbering_scheme="chothia", refine=False)
    )

    structure = result.structures[0]
    assert structure.metrics["mean_error"] == 1.0
    assert structure.metrics["max_error"] == 1.5
    assert structure.source == "immunebuilder-nanobodybuilder2"
    assert structure.get_chain_types() == {"H": "protein"}
    assert calls[0]["model"] == "nanobodybuilder2"
    assert calls[0]["numbering_scheme"] == "chothia"
    assert calls[0]["refine"] is False
    assert calls[0]["antibodies"] == [[_NANOBODY.heavy_chain, None]]

    result.export(name="nanobody", export_path=tmp_path, file_format="pdb")
    assert [path.name for path in tmp_path.rglob("*.pdb")] == ["structure_0.pdb"]


def test_worker_rejects_unknown_model():
    """The worker names the bad model instead of guessing."""
    with pytest.raises(ValueError, match="unknown model"):
        _inference.predict({"model": "tcrbuilder2", "antibodies": [], "numbering_scheme": "imgt"})


def test_setup_verifies_every_downloaded_model():
    """setup.sh checks a SHA-256 for each of the eight antibody and nanobody networks."""
    setup = (Path(_inference.__file__).parent / "setup.sh").read_text()
    for kind in ("antibody", "nanobody"):
        for index in range(1, 5):
            assert f"[{kind}_model_{index}]=" in setup


# ── Execution ────────────────────────────────────────────────────────────────


def _ca_residues(pdb: str) -> dict[str, int]:
    """Count CA atoms per chain in a PDB string."""
    counts: dict[str, int] = {}
    for line in pdb.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            counts[line[21]] = counts.get(line[21], 0) + 1
    return counts


@pytest.mark.uses_env
def test_abodybuilder2_models_trastuzumab():
    """ABodyBuilder2 returns an H/L Fv with one error estimate per residue."""
    result = run_abodybuilder2_prediction(antibody_example(), ABodyBuilder2Config())

    assert result.success
    assert result.tool_id == "abodybuilder2-prediction"
    structure = result.structures[0]
    chains = _ca_residues(structure.structure)
    assert set(chains) == {"H", "L"}
    assert structure.get_chain_types() == {"H": "protein", "L": "protein"}
    assert sum(chains.values()) == len(structure.metrics["residue_errors"])
    assert 0.0 < structure.metrics["mean_error"] < 5.0


@pytest.mark.uses_env
def test_nanobodybuilder2_unrefined_matches_refined_residues():
    """Unrefined and refined nanobody models cover the same residues with the same errors."""
    inputs = nanobody_example()
    refined = run_nanobodybuilder2_prediction(inputs, NanoBodyBuilder2Config()).structures[0]
    raw = run_nanobodybuilder2_prediction(inputs, NanoBodyBuilder2Config(refine=False)).structures[0]

    assert (
        _ca_residues(refined.structure) == _ca_residues(raw.structure) == {"H": len(refined.metrics["residue_errors"])}
    )
    assert refined.metrics["residue_errors"] == raw.metrics["residue_errors"]
    assert refined.get_chain_types() == raw.get_chain_types() == {"H": "protein"}


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("abodybuilder2-prediction")
@pytest.mark.slow
@pytest.mark.uses_env
def test_abodybuilder2_benchmark(request: pytest.FixtureRequest):
    """Benchmark modelling four copies of trastuzumab (cold + warm)."""
    inputs = ABodyBuilder2Input(antibodies=[_TRASTUZUMAB] * 4)
    config = ABodyBuilder2Config()

    result = benchmark_twice(request, "immunebuilder", lambda: run_abodybuilder2_prediction(inputs, config))

    assert len(result.structures) == 4


@pytest.mark.benchmark("nanobodybuilder2-prediction")
@pytest.mark.slow
@pytest.mark.uses_env
def test_nanobodybuilder2_benchmark(request: pytest.FixtureRequest):
    """Benchmark modelling four copies of the anti-GFP nanobody (cold + warm)."""
    inputs = NanoBodyBuilder2Input(antibodies=[_NANOBODY] * 4)
    config = NanoBodyBuilder2Config()

    result = benchmark_twice(request, "immunebuilder", lambda: run_nanobodybuilder2_prediction(inputs, config))

    assert len(result.structures) == 4
