"""Tests for DeepTMHMM 2 topology prediction."""

import pytest
from pydantic import ValidationError

from proto_tools.tools.protein_property.deeptmhmm import (
    DeepTMHMMTopologyConfig,
    DeepTMHMMTopologyInput,
    run_deeptmhmm_topology,
)
from proto_tools.tools.protein_property.deeptmhmm.deeptmhmm_topology import example_input
from tests.conftest import benchmark_twice, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_TOPOLOGY_MODULE = "proto_tools.tools.protein_property.deeptmhmm.deeptmhmm_topology"


def _record(topology: str, segments: list[list[object]], protein_type: str = "Alpha TM") -> dict[str, object]:
    return {
        "type": protein_type,
        "membrane_types": ["Eukaryotic plasma membrane"] if "TM" in protein_type else [],
        "membrane_type_probabilities": {"Eukaryotic plasma membrane": 0.9, "Golgi membrane": 0.1},
        "topology_string": topology,
        "segments": segments,
    }


# ── Validation ────────────────────────────────────────────────────────────────


def test_deeptmhmm_input_normalizes_single_lowercase_string():
    assert DeepTMHMMTopologyInput(sequences=" mkvl ").sequences == ["MKVL"]


def test_deeptmhmm_input_rejects_noncanonical_residue():
    with pytest.raises(ValidationError, match=r"non-canonical residue\(s\) \['X'\] starting at position 3"):
        DeepTMHMMTopologyInput(sequences=["MKXL"])


def test_deeptmhmm_input_rejects_empty_sequence():
    with pytest.raises(ValidationError, match="cannot be empty"):
        DeepTMHMMTopologyInput(sequences=["MKVL", " "])


# ── Output assembly ───────────────────────────────────────────────────────────


def test_deeptmhmm_builds_segments_metrics_and_exports(monkeypatch, tmp_path):
    import importlib

    module = importlib.import_module(_TOPOLOGY_MODULE)
    captured: dict[str, object] = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update(toolkit=toolkit, payload=payload)
        return {
            "predictions": [
                _record(
                    "SSSEMMMMee", [["signal", 1, 3], ["Cytoplasmic", 4, 4], ["TMhelix", 5, 8], ["Extracellular", 9, 10]]
                ),
                _record("IIII", [["inside", 1, 4]], protein_type="Globular"),
            ]
        }

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_deeptmhmm_topology(
        DeepTMHMMTopologyInput(sequences=["MKVLAAAAGG", "MKVL"]), DeepTMHMMTopologyConfig(simplify_io=True)
    )

    assert captured["toolkit"] == "deeptmhmm"
    assert captured["payload"]["simplify_io"] is True  # type: ignore[index]
    tm, globular = output.predictions
    assert [(s.name, s.start, s.end) for s in tm.segments][2] == ("TMhelix", 5, 8)
    assert tm.metrics["num_tm_segments"] == 1
    assert tm.metrics["fraction_membrane"] == pytest.approx(0.4)
    assert globular.protein_type == "Globular"
    assert globular.metrics["num_tm_segments"] == 0

    output.export(name="dtm", export_path=tmp_path, file_format="gff3")
    gff = (tmp_path / "dtm.gff3").read_text().splitlines()
    assert gff[0] == "##gff-version 3"
    assert "## seq_0 Number of predicted TMRs: 1" in gff
    assert "seq_0\tDeepTM\tTMhelix\t5\t8\t.\t.\t.\t." in gff


def test_deeptmhmm_rejects_topology_length_mismatch(monkeypatch):
    import importlib

    module = importlib.import_module(_TOPOLOGY_MODULE)

    def fake_dispatch(*args, **kwargs):
        return {"predictions": [_record("II", [["inside", 1, 2]], protein_type="Globular")]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    with pytest.raises(ValueError, match="returned a 2-residue topology for a 4-residue sequence"):
        run_deeptmhmm_topology(DeepTMHMMTopologyInput(sequences=["MKVL"]))


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_gpu
def test_deeptmhmm_separates_seven_helix_membrane_protein_from_globular():
    """Bacteriorhodopsin is a seven-helix TM protein; ubiquitin is globular."""
    inputs = example_input()
    output = run_deeptmhmm_topology(inputs)

    validate_output(output)
    assert output.tool_id == "deeptmhmm-topology"
    bacteriorhodopsin, ubiquitin = output.predictions
    for prediction, sequence in zip(output.predictions, inputs.sequences, strict=True):
        assert len(prediction.topology) == len(sequence)
        assert prediction.segments[0].start == 1
        assert prediction.segments[-1].end == len(sequence)
        assert_metrics_in_spec(prediction.metrics)
    assert bacteriorhodopsin.protein_type.startswith("Alpha TM")
    assert bacteriorhodopsin.metrics["num_tm_segments"] == 7
    assert bacteriorhodopsin.membrane_types
    assert ubiquitin.protein_type == "Globular"
    assert ubiquitin.metrics["num_tm_segments"] == 0
    assert set(ubiquitin.topology) <= {"I", "O"}

    simplified = run_deeptmhmm_topology(inputs, DeepTMHMMTopologyConfig(simplify_io=True)).predictions[0]
    assert set(simplified.topology) <= {"I", "O", "M", "S", "B", "R", "F", ">"}
    assert [(s.start, s.end) for s in simplified.segments] == [(s.start, s.end) for s in bacteriorhodopsin.segments]


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("deeptmhmm-topology")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_deeptmhmm_topology_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark deeptmhmm-topology: 50 random 400-aa protein sequences on GPU (cold + warm)."""
    inputs = DeepTMHMMTopologyInput(sequences=random_protein_sequences(n=50, length=400, seed=0))
    config = DeepTMHMMTopologyConfig()

    result = benchmark_twice(request, "deeptmhmm", lambda: run_deeptmhmm_topology(inputs, config))
    validate_output(result)

    assert result.tool_id == "deeptmhmm-topology"
    assert len(result.predictions) == 50
    assert all(len(prediction.topology) == 400 for prediction in result.predictions)
