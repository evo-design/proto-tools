"""Tests for the Absolut! lattice binding toolkit.

Input validation, the raw-binding parser and the window bookkeeping run without the binary.
The execution tests are marked ``uses_env`` and skip cleanly when no Absolut! install and
1FBI_X Structures file are staged (see the toolkit's SETUP.md).
"""

import importlib
import os
import sys
from pathlib import Path

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.tools import (
    AbsolutBindingConfig,
    AbsolutBindingInput,
    run_absolut_binding,
)
from proto_tools.tools.epitope_prediction.absolut.absolut_binding import binding_from_slides
from tests.conftest import benchmark_twice, random_protein_sequences

# The standalone run.py imports the worker-injected ``standalone_helpers`` package, which only
# sits on sys.path inside a tool venv. Add its source dir so the parser can be imported.
sys.path.insert(0, str(Path(next(iter(_shs.__path__)))))
_standalone_run = importlib.import_module("proto_tools.tools.epitope_prediction.absolut.standalone.run")

# ── Constants ────────────────────────────────────────────────────────────────

_SETUP_SH = Path(_standalone_run.__file__).parent / "setup.sh"

# A hand-written raw-binding table in Absolut!'s FinalBindings layout. Energies and pose codes are
# invented; the parser only cares about the shape. Line 2's window 01 has two tied poses (a, b).
_FINAL_BINDINGS = (
    "#Antigen 1FBI_X\n"
    "ID_slide_Variant\tCDR3\tBest\tSlide\tEnergy\tStructure\n"
    "1_00a\tCARAAHKLARIPK\tfalse\tCARAAHKLARI\t-60.5\t137443-RLRSSRUURS\n"
    "1_01a\tCARAAHKLARIPK\ttrue\tARAAHKLARIP\t-70.25\t149471-LRULSLRDLR\n"
    "1_02a\tCARAAHKLARIPK\tfalse\tRAAHKLARIPK\t-65.0\t149535-SULSLRDLRR\n"
    "2_00a\tCARDYYGSSYYW\tfalse\tCARDYYGSSYY\t-50.0\t129120-DSLSDLSLLD\n"
    "2_01a\tCARDYYGSSYYW\ttrue\tARDYYGSSYYW\t-55.0\t137187-UDRUSUDRDU\n"
    "2_01b\tCARDYYGSSYYW\ttrue\tARDYYGSSYYW\t-55.0\t116959-USSDDSRRLR\n"
)
_CDR3_BY_ID = {"1": "CARAAHKLARIPK", "2": "CARDYYGSSYYW"}


def _slides():
    """Grouped windows for the hand-written table."""
    return _standalone_run.group_slides(_standalone_run.parse_final_bindings(_FINAL_BINDINGS), _CDR3_BY_ID)


# ── Input and config validation ──────────────────────────────────────────────


def test_input_single_string_normalizes_to_list():
    """A single CDR-H3 string becomes a one-element list."""
    assert AbsolutBindingInput(cdr3_sequences="CARAAHKLARIPK").cdr3_sequences == ["CARAAHKLARIPK"]


def test_input_rejects_cdr3_shorter_than_one_window():
    """Absolut! silently skips CDR-H3s under 11 residues, so they are rejected."""
    with pytest.raises(ValueError, match="at least 11 residues"):
        AbsolutBindingInput(cdr3_sequences=["CARGDSFDYW"])


def test_input_rejects_non_standard_residues():
    """Lower-case or ambiguous residues are rejected with the offending index."""
    with pytest.raises(ValueError, match=r"cdr3_sequences\[1\].*non-standard"):
        AbsolutBindingInput(cdr3_sequences=["CARAAHKLARIPK", "CARAAHKLXRIPK"])


def test_input_rejects_empty_list():
    """An empty batch is an error rather than an empty result."""
    with pytest.raises(ValueError, match="at least one sequence"):
        AbsolutBindingInput(cdr3_sequences=[])


@pytest.mark.parametrize("antigen", ["1FBI", "lysozyme", "1FBI X", "1FB_X"])
def test_config_rejects_non_library_antigen_spelling(antigen):
    """Antigen IDs must look like <PDB>_<chains>."""
    with pytest.raises(ValueError, match="not an Absolut! library ID"):
        AbsolutBindingConfig(antigen=antigen)


@pytest.mark.parametrize("antigen", ["1FBI_X", "1CZ8_VW", "7MZF_A_FuC_5.25"])
def test_config_accepts_library_antigen_spellings(antigen):
    """Library IDs, including discretization suffixes, validate."""
    assert AbsolutBindingConfig(antigen=antigen).antigen == antigen


def test_config_local_install_is_remote_unsupported():
    """A local install directory cannot be staged to a remote worker."""
    assert AbsolutBindingConfig().remote_unsupported_reason("modal") is None
    assert "absolut_dir" in AbsolutBindingConfig(absolut_dir="/opt/absolut").remote_unsupported_reason("modal")


# ── Raw-binding parsing ──────────────────────────────────────────────────────


def test_parse_final_bindings_reads_ids_slides_and_flags():
    """Each pose row maps to its CDR3 line ID, 0-based window index and best flag."""
    records = _standalone_run.parse_final_bindings(_FINAL_BINDINGS)
    assert len(records) == 6
    assert records[1] == {
        "id": "1",
        "slide_index": 1,
        "cdr3": "CARAAHKLARIPK",
        "best": True,
        "sequence": "ARAAHKLARIP",
        "energy": -70.25,
        "structure": "149471-LRULSLRDLR",
    }


def test_parse_final_bindings_rejects_truncated_rows():
    """A row missing columns is an error, not a silently dropped pose."""
    with pytest.raises(ValueError, match="malformed raw-binding line"):
        _standalone_run.parse_final_bindings("1_00a\tCARAAHKLARIPK\tfalse\n")


def test_group_slides_pools_tied_poses_into_one_window():
    """Variants a/b of one window become one slide carrying both pose codes."""
    window = _slides()["CARDYYGSSYYW"][1]
    assert window["start"] == 2
    assert window["structures"] == ["137187-UDRUSUDRDU", "116959-USSDDSRRLR"]


def test_group_slides_rejects_a_cdr3_that_came_back_different():
    """A line ID whose CDR3 does not match what was written is an error."""
    records = _standalone_run.parse_final_bindings(_FINAL_BINDINGS)
    with pytest.raises(ValueError, match="came back as"):
        _standalone_run.group_slides(records, {"1": "CARAAHKLARIPW", "2": "CARDYYGSSYYW"})


# ── Window bookkeeping ───────────────────────────────────────────────────────


def test_binding_from_slides_takes_the_flagged_lowest_energy_window():
    """The best window is Absolut!'s flagged one, and its energy is the binding energy."""
    binding = binding_from_slides("CARAAHKLARIPK", _slides()["CARAAHKLARIPK"])
    assert binding.best_slide.sequence == "ARAAHKLARIP"
    assert binding.best_slide.start == 2
    assert binding.binding_energy == -70.25
    assert [slide.start for slide in binding.slides] == [1, 2, 3]


def test_binding_from_slides_rejects_missing_windows():
    """Every one of the L - 10 windows must come back."""
    slides = _slides()["CARAAHKLARIPK"][:2]
    with pytest.raises(ValueError, match=r"expected one per start 1\.\.3"):
        binding_from_slides("CARAAHKLARIPK", slides)


def test_binding_from_slides_rejects_a_flag_off_the_minimum():
    """A best flag on a window that is not the lowest energy is inconsistent output."""
    slides = _slides()["CARAAHKLARIPK"]
    slides[1]["best"], slides[2]["best"] = False, True
    with pytest.raises(ValueError, match="flagged windows"):
        binding_from_slides("CARAAHKLARIPK", slides)


def test_setup_never_downloads_absolut():
    """The license forbids distribution, so setup.sh must not fetch the software."""
    text = _SETUP_SH.read_text()
    for fetcher in ("curl", "wget", "git clone", "proto_download"):
        assert fetcher not in text


# ---------------------------------------------------------------------------
# Integration tests (require a staged Absolut! install and the 1FBI_X Structures file)
# ---------------------------------------------------------------------------


def _require_absolut():
    """Skip the test when no Absolut! install with Structures/ is staged on this host."""
    roots = [
        os.environ.get("ABSOLUT_HOME"),
        importlib.import_module("standalone_helpers").resolve_weights_dir("absolut"),
    ]
    if not any(root and (Path(root) / "Structures").is_dir() for root in roots):
        pytest.skip("Absolut! not staged; see the absolut toolkit SETUP.md to provision it")


@pytest.mark.uses_env
def test_absolut_binding_basic_execution():
    """Binding returns one index-aligned result per CDR-H3 with every window scored."""
    _require_absolut()
    sequences = ["CARAAHKLARIPK", "CARDIVTTWPYYAMDYW"]

    result = run_absolut_binding(AbsolutBindingInput(cdr3_sequences=sequences), AbsolutBindingConfig())

    assert result.success
    assert result.tool_id == "absolut-binding"
    assert result.antigen == "1FBI_X"
    assert [binding.cdr3 for binding in result.bindings] == sequences
    assert [len(binding.slides) for binding in result.bindings] == [3, 7]
    for binding in result.bindings:
        assert binding.binding_energy == min(slide.energy for slide in binding.slides)
        assert binding.binding_energy < 0


@pytest.mark.uses_env
def test_absolut_binding_threads_do_not_change_results():
    """Repertoire threading only partitions the work, and duplicates are bound once."""
    _require_absolut()
    sequences = ["CARAAHKLARIPK", "CAGPSTTVPYYFDYW", "CARAAHKLARIPK", "CARYYGSSYWYFDVW"]
    inputs = AbsolutBindingInput(cdr3_sequences=sequences)

    single = run_absolut_binding(inputs, AbsolutBindingConfig(num_threads=1))
    threaded = run_absolut_binding(inputs, AbsolutBindingConfig(num_threads=3))

    assert [b.model_dump() for b in single.bindings] == [b.model_dump() for b in threaded.bindings]
    assert single.bindings[0].model_dump() == single.bindings[2].model_dump()


@pytest.mark.uses_env
def test_absolut_binding_export(tmp_path):
    """CSV export writes one row per window."""
    _require_absolut()
    result = run_absolut_binding(AbsolutBindingInput(cdr3_sequences=["CARAAHKLARIPK"]), AbsolutBindingConfig())
    result.export(name="absolut", export_path=tmp_path, file_format="csv")
    lines = (tmp_path / "absolut.csv").read_text().strip().splitlines()
    assert lines[0] == "antigen,cdr3,slide,start,energy,best,structures"
    assert len(lines) == 4


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("absolut-binding")
@pytest.mark.slow
@pytest.mark.uses_env
def test_absolut_binding_benchmark(request: pytest.FixtureRequest):
    """Benchmark a 256-sequence CDR-H3 library against 1FBI_X (cold + warm)."""
    _require_absolut()
    sequences = ["CAR" + body + "W" for body in random_protein_sequences(256, 11, seed=0)]
    config = AbsolutBindingConfig(num_threads=4)

    result = benchmark_twice(
        request,
        "absolut",
        lambda: run_absolut_binding(AbsolutBindingInput(cdr3_sequences=sequences), config),
    )

    assert result.tool_id == "absolut-binding"
    assert len(result.bindings) == len(sequences)
