"""Tests for the Therapeutic Antibody Profiler (TAP) toolkit.

Validation, result parsing and export run without TAP by mocking the worker dispatch. The
execution tests are marked ``uses_env``; they build the tap env, which downloads the
ABodyBuilder2 weights.
"""

import importlib
import math
import sys
from pathlib import Path
from typing import Any

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.entities.antibody import Antibody
from proto_tools.tools import TAPDevelopabilityConfig, TAPDevelopabilityInput, run_tap_developability
from proto_tools.tools.structure_scoring.tap.tap_developability import example_input
from proto_tools.utils import ToolInstance
from tests.conftest import benchmark_twice

# The standalone run.py imports the worker-injected ``standalone_helpers`` package, which only
# sits on sys.path inside a tool venv. Add its source dir so the worker can be imported.
sys.path.insert(0, str(Path(next(iter(_shs.__path__)))))
_run = importlib.import_module("proto_tools.tools.structure_scoring.tap.standalone.run")

# ── Constants ────────────────────────────────────────────────────────────────

_TRASTUZUMAB = example_input().antibodies[0]

# A TAP result dictionary in the shape profile_sequence returns; the values are invented.
_TAP_RESULT: dict[str, Any] = {
    "name": "Fv1",
    "HCDRs": {"imgt": {"cdrh1": "GFNIKDTY", "cdrh2": "IYPTNGYT", "cdrh3": "SRWGGDGFYAMDY", "fwh1": "EVQ"}},
    "LCDRs": {"imgt": {"cdrl1": "QDVNTA", "cdrl2": "SAS", "cdrl3": "QQHYTTPPT", "fwl1": "DIQ"}},
    "H3 Length": 13,
    "Total CDR Length": 47,
    "Hydrophobicity and Charge": {
        0: {
            "Patch_Hydrophob_CDR": 120.5,
            "Patch_Pos_Charge_CDR": 0.4,
            "Patch_Neg_Charge_CDR": 1.6,
            "Net Heavy Fv Charge": 2.0,
            "Net Light Fv Charge": -3.5,
        }
    },
    "Flags": {"L": "green", "PSH": "green", "PPC": "green", "PNC": "amber", "SFvCSP": "amber"},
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
    assert len(TAPDevelopabilityInput(antibodies=_TRASTUZUMAB).antibodies) == 1


@pytest.mark.parametrize("missing", ["heavy_chain", "light_chain"])
def test_input_requires_paired_chains(missing):
    """TAP models a paired Fv, so a lone chain is rejected."""
    chains = _TRASTUZUMAB.model_dump()
    chains[missing] = None
    with pytest.raises(ValueError, match=f"no {missing}"):
        TAPDevelopabilityInput(antibodies=[Antibody(**chains)])


def test_input_rejects_non_standard_residues():
    """Gaps and unknown residues are rejected before numbering."""
    with pytest.raises(ValueError, match="non-standard"):
        TAPDevelopabilityInput(antibodies=[Antibody(heavy_chain="EVQLX", light_chain=_TRASTUZUMAB.light_chain)])


def test_config_rejects_unknown_hydrophobicity_scale():
    """Only TAP's five hydrophobicity scales are accepted."""
    with pytest.raises(ValueError):
        TAPDevelopabilityConfig(hydrophobicity_scale="hopp_woods")


# ── Worker contract ──────────────────────────────────────────────────────────


def test_summarize_reads_the_selected_scale_and_imgt_cdrs():
    """The worker keeps the five guideline metrics, the flags and only the IMGT CDR strings."""
    record = _run.summarize(_TAP_RESULT, 0)

    assert record["total_cdr_length"] == 47
    assert record["psh"] == 120.5
    assert math.isclose(record["sfvcsp"], -7.0)
    assert record["flags"] == {
        "total_cdr_length": "green",
        "psh": "green",
        "ppc": "green",
        "pnc": "amber",
        "sfvcsp": "amber",
    }
    assert record["heavy_cdrs"] == {"cdrh1": "GFNIKDTY", "cdrh2": "IYPTNGYT", "cdrh3": "SRWGGDGFYAMDY"}
    assert set(record["light_cdrs"]) == {"cdrl1", "cdrl2", "cdrl3"}


def test_tool_counts_flags_and_sends_scale_index(mock_dispatch, tmp_path):
    """Flag counts are derived from the flags; the scale is sent as TAP's --hscale index."""
    calls = mock_dispatch({"results": [_run.summarize(_TAP_RESULT, 0)]})

    result = run_tap_developability(
        TAPDevelopabilityInput(antibodies=[_TRASTUZUMAB]), TAPDevelopabilityConfig(hydrophobicity_scale="hessa")
    )

    profile = result.profiles[0]
    assert profile.num_red_flags == 0
    assert profile.num_amber_flags == 2
    assert profile.flags.pnc == "amber"
    assert calls[0]["hydrophobicity_scale"] == 2
    assert calls[0]["antibodies"] == [[_TRASTUZUMAB.heavy_chain, _TRASTUZUMAB.light_chain]]

    result.export(name="tap", export_path=tmp_path, file_format="csv")
    lines = (tmp_path / "tap.csv").read_text().strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("index,total_cdr_length,cdrh3_length,psh,ppc,pnc,sfvcsp,num_red_flags")


def test_worker_rejects_unknown_operation():
    """The worker names the bad operation instead of guessing."""
    with pytest.raises(ValueError, match="unknown operation"):
        _run.dispatch({"operation": "model"})


# ── Execution ────────────────────────────────────────────────────────────────


@pytest.mark.uses_env
def test_tap_profiles_trastuzumab():
    """Trastuzumab gets TAP's IMGT CDRs, finite guideline values and a flag for each guideline."""
    result = run_tap_developability(example_input(), TAPDevelopabilityConfig())

    assert result.success
    assert result.tool_id == "tap-developability"
    profile = result.profiles[0]
    assert profile.heavy_cdrs["cdrh3"] == "SRWGGDGFYAMDY"
    assert profile.cdrh3_length == 13
    assert profile.total_cdr_length == sum(
        len(cdr) for cdr in (*profile.heavy_cdrs.values(), *profile.light_cdrs.values())
    )
    for metric in ("psh", "ppc", "pnc", "sfvcsp"):
        assert math.isfinite(profile[metric])
    assert set(profile.flags.model_dump().values()) <= {"green", "amber", "red"}


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("tap-developability")
@pytest.mark.slow
@pytest.mark.uses_env
def test_tap_developability_benchmark(request: pytest.FixtureRequest):
    """Benchmark profiling four copies of trastuzumab (cold + warm)."""
    inputs = TAPDevelopabilityInput(antibodies=[_TRASTUZUMAB] * 4)
    config = TAPDevelopabilityConfig()

    result = benchmark_twice(request, "tap", lambda: run_tap_developability(inputs, config))

    assert len(result.profiles) == 4
