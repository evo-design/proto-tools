"""Tests for the DeepSpCas9 and Seq-deepCpf1 guide activity tools."""

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import (
    DeepNucleaseAsCpf1Config,
    DeepNucleaseAsCpf1Input,
    DeepNucleaseSpCas9Config,
    DeepNucleaseSpCas9Input,
    GuideActivityMetrics,
    GuideActivityResult,
    run_deep_nuclease_ascpf1,
    run_deep_nuclease_spcas9,
)
from proto_tools.tools.sequence_scoring.deep_nuclease.shared_data_models import GuideActivityOutput
from tests.tool_infra_tests.test_export_functionality import validate_export_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_scoring/deep_nuclease/standalone"

# Contexts from the genet documentation (SpCas9) and the upstream DeepCpf1 example input (AsCpf1).
_SPCAS9_CONTEXTS = [
    "TCACCTTCGTTTTTTTCCTTCTGCAGGAGG",
    "CCTTCGTTTTTTTCCTTCTGCAGGAGGACA",
    "CTTTCAAGAACTCTTCCACCTCCATGGTGT",
]
# Upstream output_example.txt, Seq-deepCpf1 column.
_ASCPF1_EXPECTED = {
    "TGACTTTGAATGGAGTCGTGAGCGCAAGAACGCT": 55.699306,
    "GTTATTTGAGCAATGCCACTTAATAAACATGTAA": 53.469837,
}


# ── Input validation ─────────────────────────────────────────────────────────


def test_spcas9_input_normalizes_single_rna_context():
    inputs = DeepNucleaseSpCas9Input(sequences="ucaccuucguuuuuuuccuucugcaggagg")
    assert inputs.sequences == ["TCACCTTCGTTTTTTTCCTTCTGCAGGAGG"]


def test_spcas9_input_rejects_missing_pam():
    with pytest.raises(ValidationError, match="NGG PAM at positions 25-27"):
        DeepNucleaseSpCas9Input(sequences=["TCACCTTCGTTTTTTTCCTTCTGCAGCTGG"])


def test_spcas9_input_rejects_wrong_length():
    with pytest.raises(ValidationError, match="exactly 30 nt; got 29"):
        DeepNucleaseSpCas9Input(sequences=["CACCTTCGTTTTTTTCCTTCTGCAGGAGG"])


def test_ascpf1_input_rejects_missing_ttt_pam():
    with pytest.raises(ValidationError, match="TTTV PAM"):
        DeepNucleaseAsCpf1Input(sequences=["TGACGTTGAATGGAGTCGTGAGCGCAAGAACGCT"])


def test_ascpf1_input_rejects_ambiguous_bases():
    with pytest.raises(ValidationError, match="non-canonical bases"):
        DeepNucleaseAsCpf1Input(sequences=["TGACTTTGAATGGAGTCGTGAGCGCAAGAACGCN"])


def test_setup_downloads_every_weight_file_the_worker_loads():
    tree = ast.parse((_STANDALONE / "inference.py").read_text())
    constants = {
        target.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in {"SPCAS9_CHECKPOINT", "SEQ_DEEPCPF1_WEIGHTS"}
    }
    assert len(constants) == 2
    setup = (_STANDALONE / "setup.sh").read_text()
    assert f'SPCAS9="{constants["SPCAS9_CHECKPOINT"]}"' in setup
    assert f'"$WEIGHTS_DIR/{constants["SEQ_DEEPCPF1_WEIGHTS"]}"' in setup


# ── Export ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("file_format", ["csv", "json"])
def test_export_formats(tmp_path, file_format):
    output = GuideActivityOutput(
        results=[
            GuideActivityResult(
                sequence=_SPCAS9_CONTEXTS[0],
                protospacer=_SPCAS9_CONTEXTS[0][4:24],
                pam=_SPCAS9_CONTEXTS[0][24:27],
                metrics=GuideActivityMetrics(score=42.0),
            )
        ],
        model_name="DeepSpCas9",
    )
    output.export(name="deep_nuclease", export_path=str(tmp_path), file_format=file_format)
    assert validate_export_output(tmp_path / f"deep_nuclease.{file_format}")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_deep_nuclease_spcas9_scores_contexts_in_order():
    result = run_deep_nuclease_spcas9(DeepNucleaseSpCas9Input(sequences=_SPCAS9_CONTEXTS), DeepNucleaseSpCas9Config())
    assert result.success and result.tool_id == "deep-nuclease-spcas9"
    assert [r.sequence for r in result.results] == _SPCAS9_CONTEXTS
    assert result.results[0].protospacer == "CTTCGTTTTTTTCCTTCTGC"
    scores = [r.metrics.score for r in result.results]
    assert len(set(scores)) == 3
    assert all(-20.0 < s < 120.0 for s in scores)


@pytest.mark.uses_env
def test_deep_nuclease_ascpf1_matches_upstream_example():
    """Seq-deepCpf1 reproduces the scores in the authors' output_example.txt."""
    sequences = list(_ASCPF1_EXPECTED)
    result = run_deep_nuclease_ascpf1(DeepNucleaseAsCpf1Input(sequences=sequences), DeepNucleaseAsCpf1Config())
    assert result.success and result.tool_id == "deep-nuclease-ascpf1"
    for row in result.results:
        assert row.metrics.score == pytest.approx(_ASCPF1_EXPECTED[row.sequence], abs=1e-4)
    assert result.results[0].pam == "TTTG"


@pytest.mark.benchmark("deep-nuclease-spcas9")
@pytest.mark.slow
@pytest.mark.uses_env
def test_deep_nuclease_spcas9_benchmark(request):
    """Benchmark DeepSpCas9 on 1,000 valid, distinct 30-nt SpCas9 contexts (cold + warm)."""
    from tests.conftest import benchmark_twice

    bases = "ACGT"
    contexts = [
        "A" * 19 + "".join(bases[(index >> shift) & 3] for shift in (8, 6, 4, 2, 0)) + "TGGGCA"
        for index in range(1_000)
    ]
    inputs = DeepNucleaseSpCas9Input(sequences=contexts)
    result = benchmark_twice(
        request, "deep_nuclease", lambda: run_deep_nuclease_spcas9(inputs, DeepNucleaseSpCas9Config())
    )
    assert result.success and len(result.results) == len(contexts)


@pytest.mark.benchmark("deep-nuclease-ascpf1")
@pytest.mark.slow
@pytest.mark.uses_env
def test_deep_nuclease_ascpf1_benchmark(request):
    """Benchmark Seq-deepCpf1 on 1,000 valid, distinct 34-nt AsCpf1 contexts (cold + warm)."""
    from tests.conftest import benchmark_twice

    bases = "ACGT"
    contexts = [
        "TGACTTTG" + "A" * 18 + "".join(bases[(index >> shift) & 3] for shift in (8, 6, 4, 2, 0)) + "GCT"
        for index in range(1_000)
    ]
    inputs = DeepNucleaseAsCpf1Input(sequences=contexts)
    result = benchmark_twice(
        request, "deep_nuclease", lambda: run_deep_nuclease_ascpf1(inputs, DeepNucleaseAsCpf1Config())
    )
    assert result.success and len(result.results) == len(contexts)
