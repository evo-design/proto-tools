"""Tests for the pLannotate plasmid annotation tool."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    PlannotateAnnotateConfig,
    PlannotateAnnotateInput,
    PlannotateAnnotateOutput,
    PlannotateSequenceResult,
    PlasmidFeature,
    run_plannotate_annotate,
)
from tests.tool_infra_tests.test_export_functionality import validate_export_output

_PUC19 = "".join(
    line.strip()
    for line in (Path(__file__).resolve().parents[2] / "proto_tools/tools/gene_annotation/plannotate/examples/pUC19.fa")
    .read_text()
    .splitlines()
    if not line.startswith(">")
)


def _feature(**overrides: object) -> PlasmidFeature:
    fields: dict[str, object] = {
        "name": "AmpR",
        "feature_id": "AmpR_(2)",
        "type": "CDS",
        "database": "snapgene",
        "start": 885,
        "end": 1745,
        "strand": "+",
        "percent_identity": 99.8,
        "percent_match": 100.0,
        "fragment": False,
        "evalue": 0.0,
    }
    fields.update(overrides)
    return PlasmidFeature(**fields)  # type: ignore[arg-type]


# ── Input validation ─────────────────────────────────────────────────────────


def test_input_normalizes_single_sequence():
    assert PlannotateAnnotateInput(sequences="acg t\nnn").sequences == ["ACGTNN"]


def test_input_rejects_rna_and_protein_characters():
    with pytest.raises(ValidationError, match="non-DNA characters: EU"):
        PlannotateAnnotateInput(sequences=["ACGUE"])


def test_input_rejects_empty_sequence():
    with pytest.raises(ValidationError, match="sequence 0 is empty"):
        PlannotateAnnotateInput(sequences=[""])


# ── Data model properties and export ─────────────────────────────────────────


def test_sequence_result_feature_names():
    result = PlannotateSequenceResult(
        sequence_id="seq_0", features=[_feature(), _feature(name="ori", type="rep_origin")]
    )
    assert result.feature_names == ["AmpR", "ori"]


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    output = PlannotateAnnotateOutput(
        results=[
            PlannotateSequenceResult(sequence_id="seq_0", features=[_feature()]),
            PlannotateSequenceResult(sequence_id="seq_1"),
        ]
    )
    output.export(name="plannotate", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"plannotate.{file_format}")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_plannotate_annotate_puc19_core_features():
    """pUC19 carries AmpR, the pMB1-derived ori and lacZ-alpha."""
    result = run_plannotate_annotate(PlannotateAnnotateInput(sequences=[_PUC19]), PlannotateAnnotateConfig())
    assert result.success and result.tool_id == "plannotate-annotate"
    features = {f.name: f for f in result.results[0].features}
    assert {"AmpR", "ori"} <= set(features)
    amp = features["AmpR"]
    assert amp.strand == "+" and amp.end - amp.start + 1 == 861


@pytest.mark.uses_env
def test_plannotate_annotate_recovers_origin_spanning_feature():
    """Rotating pUC19 so AmpR spans base 1 still finds AmpR on the circular sequence, as start > end."""
    rotated = _PUC19[1300:] + _PUC19[:1300]
    result = run_plannotate_annotate(PlannotateAnnotateInput(sequences=[rotated]), PlannotateAnnotateConfig(fast=True))
    amp = next(f for f in result.results[0].features if f.name == "AmpR")
    assert amp.start > amp.end
    assert (len(rotated) - amp.start + 1) + amp.end == 861


@pytest.mark.benchmark("plannotate-annotate")
@pytest.mark.slow
@pytest.mark.uses_env
def test_plannotate_annotate_benchmark(request):
    """Benchmark plannotate-annotate on pUC19 plus three 5 kb random backgrounds (cold + warm)."""
    from tests.conftest import benchmark_twice, random_dna_sequences

    sequences = [_PUC19, *random_dna_sequences(n=3, length=5_000, seed=0)]
    inputs = PlannotateAnnotateInput(sequences=sequences)
    result = benchmark_twice(request, "plannotate", lambda: run_plannotate_annotate(inputs, PlannotateAnnotateConfig()))
    assert result.success and len(result.results) == 4
    assert "AmpR" in result.results[0].feature_names
