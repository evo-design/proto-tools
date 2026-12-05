"""Tests for the Saluki mRNA half-life tool."""

import csv
import re
from pathlib import Path

import pytest

from proto_tools.tools.sequence_scoring.saluki import (
    SalukiHalfLifeConfig,
    SalukiHalfLifeInput,
    SalukiHalfLifeOutput,
    SalukiPrediction,
    SalukiTranscript,
    run_saluki_half_life,
)
from proto_tools.tools.sequence_scoring.saluki.saluki_half_life import SALUKI_FOLDS, example_input
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_export_output, validate_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_scoring/saluki/standalone"


# ── Validation ────────────────────────────────────────────────────────────────


def test_transcript_normalizes_uracil_and_sorts_exon_ends():
    transcript = SalukiTranscript(sequence="acgu" * 10, exon_ends=[40, 12, 12])
    assert transcript.sequence == "ACGT" * 10
    assert transcript.exon_ends == [12, 40]


def test_input_reads_bare_sequences_as_unannotated():
    inputs = SalukiHalfLifeInput(transcripts="ACGT" * 10)
    assert inputs.transcripts[0].cds_start is None and inputs.transcripts[0].exon_ends == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sequence": "ACGN"}, "only A, C, G, T or U"),
        ({"sequence": "A" * 30, "cds_start": 1}, "both cds_start and cds_end"),
        ({"sequence": "A" * 30, "cds_start": 1, "cds_end": 10}, "multiple of 3"),
        ({"sequence": "A" * 30, "cds_start": 25, "cds_end": 33}, "within 1-30"),
        ({"sequence": "A" * 30, "exon_ends": [31]}, "exon_ends must lie within"),
    ],
)
def test_transcript_rejects_bad_annotation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SalukiTranscript(**kwargs)


def test_config_rejects_unknown_checkpoint():
    with pytest.raises(ValueError, match="model_checkpoint must be"):
        SalukiHalfLifeConfig(model_checkpoint="f0_c5")


def test_minimal_config_uses_one_model():
    assert SalukiHalfLifeConfig.minimal().model_checkpoint == "f0_c0"


def test_weights_manifest_covers_every_model():
    manifest = (_STANDALONE / "weights_sha256.txt").read_text().split()
    paths = manifest[1::2]
    assert len(paths) == 150 and all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in manifest[::2])
    assert {path.split("/")[0] for path in paths} == set(SALUKI_FOLDS)
    assert {path.split("/")[1] for path in paths} == {"model0_best.h5", "model1_best.h5", "params.json"}


def test_dispatch_payload_and_mean(monkeypatch):
    import proto_tools.tools.sequence_scoring.saluki.saluki_half_life as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update(toolkit=toolkit, payload=payload)
        return {"predictions": [[0.5, 1.5] for _ in payload["transcripts"]]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_saluki_half_life(example_input(), SalukiHalfLifeConfig(species="mouse"))
    assert captured["toolkit"] == "saluki"
    assert captured["payload"]["models"] == SALUKI_FOLDS
    assert captured["payload"]["species"] == "mouse"
    assert output.results[0].half_life == 1.0


# ── Export ────────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_output():
    return SalukiHalfLifeOutput(results=[SalukiPrediction(half_life=0.25, model_predictions=[0.25])])


def test_export_csv(sample_output, tmp_path):
    sample_output.export(name="saluki", export_path=str(tmp_path), file_format="csv")
    rows = list(csv.DictReader((tmp_path / "saluki.csv").read_text().splitlines()))
    assert rows == [{"transcript_index": "0", "half_life": "0.25"}]


def test_export_json(sample_output, tmp_path):
    sample_output.export(name="saluki", export_path=str(tmp_path), file_format="json")
    assert validate_export_output(tmp_path / "saluki.json")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_saluki_single_model_both_heads():
    """One model per head returns one finite prediction per transcript; the heads differ."""
    inputs = example_input()
    human = run_saluki_half_life(inputs, SalukiHalfLifeConfig(model_checkpoint="f0_c0", species="human"))
    validate_output(human)
    mouse = run_saluki_half_life(inputs, SalukiHalfLifeConfig(model_checkpoint="f0_c0", species="mouse"))
    assert len(human.results[0].model_predictions) == 1
    assert human.results[0].half_life != mouse.results[0].half_life


@pytest.mark.uses_env
def test_saluki_ensemble_and_annotation_sensitivity():
    """The ensemble returns 50 predictions, and removing the CDS and splice tracks changes the score."""
    annotated = example_input().transcripts[0]
    bare = SalukiTranscript(sequence=annotated.sequence)
    result = run_saluki_half_life(SalukiHalfLifeInput(transcripts=[annotated, bare]), SalukiHalfLifeConfig())
    validate_output(result)
    assert len(result.results[0].model_predictions) == 50
    assert abs(result.results[0].half_life - result.results[1].half_life) > 1e-4


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("saluki-half-life")
@pytest.mark.slow
def test_saluki_half_life_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark saluki-half-life: 64 copies of the example transcript, 50-model ensemble (cold + warm)."""
    inputs = SalukiHalfLifeInput(transcripts=example_input().transcripts * 64)
    result = benchmark_twice(request, "saluki-half-life", lambda: run_saluki_half_life(inputs))
    validate_output(result)
    assert len(result.results) == 64
