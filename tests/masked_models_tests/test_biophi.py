"""Tests for the BioPhi Sapiens humanization and OASis humanness toolkit.

Validation, result parsing and export run without BioPhi by mocking the worker dispatch. The
execution tests are marked ``uses_env``; they need the biophi env, whose setup downloads the
OASis peptide database.
"""

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.entities.antibody import Antibody
from proto_tools.tools import (
    BioPhiOASisHumannessConfig,
    BioPhiOASisHumannessInput,
    BioPhiSapiensHumanizeConfig,
    BioPhiSapiensHumanizeInput,
    run_biophi_oasis_humanness,
    run_biophi_sapiens_humanize,
)
from proto_tools.tools.masked_models.biophi.biophi_sapiens_humanize import example_input
from proto_tools.utils import ToolInstance
from tests.conftest import benchmark_twice

# The standalone inference.py imports the worker-injected ``standalone_helpers`` package, which
# only sits on sys.path inside a tool venv. Add its source dir so the worker can be imported.
sys.path.insert(0, str(Path(next(iter(_shs.__path__)))))
_inference = importlib.import_module("proto_tools.tools.masked_models.biophi.standalone.inference")

# ── Constants ────────────────────────────────────────────────────────────────

_SETUP_SH = Path(_inference.__file__).parent / "setup.sh"
_EXAMPLE = example_input().antibodies[0]


def _chain_humanization(sequence: str, mutations: list[dict[str, str]]) -> dict[str, Any]:
    """A worker-shaped chain humanization record."""
    return {
        "chain_type": "H",
        "parental_sequence": sequence,
        "humanized_sequence": sequence,
        "mutations": mutations,
    }


def _chain_humanness(identity: float) -> dict[str, Any]:
    """A worker-shaped chain humanness record."""
    return {
        "chain_type": "H",
        "oasis_identity": identity,
        "oasis_percentile": 0.5,
        "germline_content": 0.8,
        "num_peptides": 110,
        "num_human_peptides": 90,
        "v_germline": "IGHV4-59*01",
        "j_germline": "IGHJ4*01",
    }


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


def test_input_single_antibody_normalizes_to_list():
    """A single Antibody becomes a one-element list."""
    inputs = BioPhiSapiensHumanizeInput(antibodies=Antibody(heavy_chain=_EXAMPLE.heavy_chain))
    assert len(inputs.antibodies) == 1


def test_input_rejects_non_standard_residues():
    """Gaps, stops and lowercase residues are rejected before numbering."""
    with pytest.raises(ValueError, match="non-standard"):
        BioPhiOASisHumannessInput(antibodies=[Antibody(heavy_chain="QVQLKESG-PGLV")])


def test_config_rejects_vernier_backmutation_with_humanized_cdrs():
    """BioPhi refuses Vernier back-mutation when the CDRs are humanized too."""
    with pytest.raises(ValueError, match="backmutate_vernier"):
        BioPhiSapiensHumanizeConfig(humanize_cdrs=True, backmutate_vernier=True)


def test_config_rejects_unknown_numbering_scheme():
    """Only the schemes abnumber numbers are accepted."""
    with pytest.raises(ValueError):
        BioPhiSapiensHumanizeConfig(scheme="martin")


@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_oasis_config_rejects_fraction_outside_open_interval(fraction):
    """The prevalence threshold is a fraction strictly between 0 and 1."""
    with pytest.raises(ValueError):
        BioPhiOASisHumannessConfig(min_fraction_subjects=fraction)


# ── Worker contract (mocked) ─────────────────────────────────────────────────


def test_humanize_sums_mutations_and_keeps_missing_chains(mock_dispatch):
    """num_mutations counts both chains; an absent chain stays None."""
    mutations = [{"position": "H5", "parental": "K", "humanized": "V"}]
    calls = mock_dispatch(
        {
            "results": [
                [_chain_humanization(_EXAMPLE.heavy_chain, mutations * 2), None],
                [None, _chain_humanization(_EXAMPLE.light_chain, mutations)],
            ]
        }
    )
    inputs = BioPhiSapiensHumanizeInput(
        antibodies=[Antibody(heavy_chain=_EXAMPLE.heavy_chain), Antibody(light_chain=_EXAMPLE.light_chain)]
    )

    result = run_biophi_sapiens_humanize(inputs, BioPhiSapiensHumanizeConfig(iterations=2))

    assert [h.num_mutations for h in result.humanizations] == [2, 1]
    assert result.humanizations[0].light_chain is None
    assert result.humanizations[1].heavy_chain is None
    assert calls[0]["operation"] == "humanize"
    assert calls[0]["iterations"] == 2
    assert calls[0]["antibodies"] == [[_EXAMPLE.heavy_chain, None], [None, _EXAMPLE.light_chain]]


def test_oasis_parses_per_chain_and_antibody_metrics(mock_dispatch, tmp_path):
    """Antibody-level metrics come from BioPhi; CSV export writes one row per antibody."""
    calls = mock_dispatch(
        {
            "results": [
                {
                    "heavy": _chain_humanness(0.8),
                    "light": None,
                    "oasis_identity": 0.8,
                    "oasis_percentile": 0.6,
                    "germline_content": 0.75,
                }
            ]
        }
    )
    inputs = BioPhiOASisHumannessInput(antibodies=[Antibody(heavy_chain=_EXAMPLE.heavy_chain)])

    result = run_biophi_oasis_humanness(inputs, BioPhiOASisHumannessConfig(min_fraction_subjects=0.5))

    humanness = result.humanness[0]
    assert humanness.oasis_identity == 0.8
    assert humanness.heavy_chain is not None
    assert humanness.heavy_chain.v_germline == "IGHV4-59*01"
    assert humanness.light_chain is None
    assert calls[0]["operation"] == "oasis"
    assert calls[0]["min_fraction_subjects"] == 0.5

    result.export(name="oasis", export_path=tmp_path, file_format="csv")
    lines = (tmp_path / "oasis.csv").read_text().strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("index,oasis_identity,oasis_percentile,germline_content,vh_oasis_identity")


def test_worker_rejects_unknown_operation():
    """The worker names the bad operation instead of guessing."""
    with pytest.raises(ValueError, match="unknown operation"):
        _inference.dispatch({"operation": "graft"})


def test_setup_checks_the_oasis_download():
    """setup.sh pins BioPhi to a commit and verifies the OASis download checksum."""
    setup = _SETUP_SH.read_text()
    assert "28fa18135b3ef1710970f72b5953cbc5" in setup
    assert "BIOPHI_COMMIT=524a76ba4f4ad8e9ee5787a7cbb5e50f524597d4" in setup
    assert "curl" not in setup
    assert "wget" not in setup


# ── Execution ────────────────────────────────────────────────────────────────


@pytest.mark.uses_env
def test_sapiens_humanize_example_keeps_cdrs():
    """Humanizing D1.3 mutates the frameworks, keeps the CDRs and lengths, and is deterministic."""
    inputs = example_input()
    config = BioPhiSapiensHumanizeConfig()

    first = run_biophi_sapiens_humanize(inputs, config)
    second = run_biophi_sapiens_humanize(inputs, config)

    assert first.success
    assert first.tool_id == "biophi-sapiens-humanize"
    humanization = first.humanizations[0]
    assert humanization.num_mutations > 0
    for chain in (humanization.heavy_chain, humanization.light_chain):
        assert chain is not None
        assert len(chain.humanized_sequence) == len(chain.parental_sequence)
        assert chain.humanized_sequence != chain.parental_sequence
    assert humanization.heavy_chain is not None
    assert humanization.heavy_chain.chain_type == "H"
    assert first.humanizations[0].model_dump() == second.humanizations[0].model_dump()


@pytest.mark.uses_env
def test_oasis_humanness_rises_after_humanization():
    """OASis scores lie in [0, 1], and Sapiens humanization raises the D1.3 OASis identity."""
    parental = example_input()
    humanized = run_biophi_sapiens_humanize(parental, BioPhiSapiensHumanizeConfig()).humanizations[0]
    assert humanized.heavy_chain is not None
    assert humanized.light_chain is not None
    humanized_input = BioPhiOASisHumannessInput(
        antibodies=[
            Antibody(
                heavy_chain=humanized.heavy_chain.humanized_sequence,
                light_chain=humanized.light_chain.humanized_sequence,
            )
        ]
    )

    before = run_biophi_oasis_humanness(parental, BioPhiOASisHumannessConfig()).humanness[0]
    after = run_biophi_oasis_humanness(humanized_input, BioPhiOASisHumannessConfig()).humanness[0]

    for result in (before, after):
        for metric in ("oasis_identity", "oasis_percentile", "germline_content"):
            assert 0.0 <= result[metric] <= 1.0
        assert result.heavy_chain is not None
        assert result.heavy_chain.v_germline.startswith("IGHV")
    assert after.oasis_identity > before.oasis_identity


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("biophi-sapiens-humanize")
@pytest.mark.slow
@pytest.mark.uses_env
def test_biophi_sapiens_humanize_benchmark(request: pytest.FixtureRequest):
    """Benchmark humanizing 16 copies of the D1.3 Fv (cold + warm)."""
    inputs = BioPhiSapiensHumanizeInput(antibodies=[_EXAMPLE] * 16)
    config = BioPhiSapiensHumanizeConfig()

    result = benchmark_twice(request, "biophi", lambda: run_biophi_sapiens_humanize(inputs, config))

    assert len(result.humanizations) == 16


@pytest.mark.benchmark("biophi-oasis-humanness")
@pytest.mark.slow
@pytest.mark.uses_env
def test_biophi_oasis_humanness_benchmark(request: pytest.FixtureRequest):
    """Benchmark OASis scoring of 16 copies of the D1.3 Fv (cold + warm)."""
    inputs = BioPhiOASisHumannessInput(antibodies=[_EXAMPLE] * 16)
    config = BioPhiOASisHumannessConfig()

    result = benchmark_twice(request, "biophi", lambda: run_biophi_oasis_humanness(inputs, config))

    assert len(result.humanness) == 16
