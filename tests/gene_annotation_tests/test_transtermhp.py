"""Tests for the TransTermHP terminator prediction tool."""

import pytest

from proto_tools.tools.gene_annotation.transtermhp import (
    TransTermHPConfig,
    TransTermHPInput,
    TransTermHPOutput,
    TransTermHPSequenceResult,
    TransTermHPTerminator,
    run_transtermhp,
)
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.tool_infra_tests.test_export_functionality import (
    validate_export_output,
    validate_output,
)

_persistent_tool = make_persistent_fixture("transtermhp", gpu=False)

_FLANK = "ATGACCATGATTACGGATTCACTGGCC"
# Phage lambda tR2 terminator region: GCCCGC CTAATGA GCGGGC hairpin then TTTTTTTT.
_LAMBDA_TR2 = _FLANK + "AATTCAGGGAACCTGCGCTTGGAGAAATAGCCCGCCTAATGAGCGGGCTTTTTTTTGAACAAAAGAATTC" + _FLANK


def _reverse_complement(seq: str) -> str:
    return seq[::-1].translate(str.maketrans("ACGT", "TGCA"))


def _make_terminator(confidence: int = 90) -> TransTermHPTerminator:
    return TransTermHPTerminator(
        start=57,
        end=75,
        strand="+",
        confidence=confidence,
        hairpin_score=-8.8,
        tail_score=-5.75,
        left_flank="GCGCTTGGAGAAATA",
        left_stem="GCCCGC",
        loop="CTAATGA",
        right_stem="GCGGGC",
        right_flank="TTTTTTTTGAACAAA",
    )


# ── Input validation ─────────────────────────────────────────────────────


def test_input_single_sequence_normalization():
    inp = TransTermHPInput(sequences=_LAMBDA_TR2)
    assert inp.sequences == [_LAMBDA_TR2]


def test_input_rejects_short_sequence():
    with pytest.raises(ValueError, match="needs at least 75"):
        TransTermHPInput(sequences=["ACGT" * 18])


def test_input_rejects_non_acgt():
    with pytest.raises(ValueError, match="only A, C, G and T"):
        TransTermHPInput(sequences=["N" * 80])


# ── Data model properties ────────────────────────────────────────────────


def test_sequence_result_max_confidence():
    result = TransTermHPSequenceResult(sequence_id="seq_0", terminators=[_make_terminator(80), _make_terminator(100)])
    assert result.max_confidence == 100
    assert TransTermHPSequenceResult(sequence_id="seq_1").max_confidence is None


# ── Export ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_output():
    return TransTermHPOutput(results=[TransTermHPSequenceResult(sequence_id="seq_0", terminators=[_make_terminator()])])


def test_export_csv(sample_output, tmp_path):
    sample_output.export(name="transtermhp", export_path=str(tmp_path), file_format="csv")
    assert validate_export_output(tmp_path / "transtermhp.csv")


def test_export_json(sample_output, tmp_path):
    sample_output.export(name="transtermhp", export_path=str(tmp_path), file_format="json")
    assert validate_export_output(tmp_path / "transtermhp.json")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_transtermhp_finds_lambda_tr2():
    """The tR2 hairpin and its eight-T tail are called on the + strand at full confidence."""
    result = run_transtermhp(TransTermHPInput(sequences=[_LAMBDA_TR2]), TransTermHPConfig())
    validate_output(result)
    plus = [t for t in result.results[0].terminators if t.strand == "+"]
    assert any(t.confidence == 100 and t.left_stem == "GCCCGC" and t.right_flank.startswith("TTTTTTTT") for t in plus)


@pytest.mark.uses_env
def test_transtermhp_reverse_complement_maps_to_minus_strand():
    """The reverse-complemented region yields the same call on the - strand, with start <= end."""
    forward = run_transtermhp(TransTermHPInput(sequences=[_LAMBDA_TR2]), TransTermHPConfig()).results[0]
    reverse = run_transtermhp(
        TransTermHPInput(sequences=[_reverse_complement(_LAMBDA_TR2)]), TransTermHPConfig()
    ).results[0]
    length = len(_LAMBDA_TR2)
    best = max(forward.terminators, key=lambda t: t.confidence)
    mirrored = [t for t in reverse.terminators if t.strand == "-" and t.confidence == best.confidence]
    assert any(t.start == length - best.end + 1 and t.end == length - best.start + 1 for t in mirrored)
    assert all(t.start <= t.end for t in reverse.terminators)


@pytest.mark.uses_env
def test_transtermhp_min_confidence_filters_calls():
    """Raising min_confidence never adds calls, and every reported call meets the threshold."""
    low = run_transtermhp(TransTermHPInput(sequences=[_LAMBDA_TR2]), TransTermHPConfig(min_confidence=0))
    high = run_transtermhp(TransTermHPInput(sequences=[_LAMBDA_TR2]), TransTermHPConfig(min_confidence=90))
    assert len(high.results[0].terminators) <= len(low.results[0].terminators)
    assert all(t.confidence >= 90 for t in high.results[0].terminators)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("transtermhp")
@pytest.mark.slow
def test_transtermhp_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark transtermhp: 100 tR2 variants with distinct spacers (cold + warm)."""
    bases = "ACGT"
    sequences = [_LAMBDA_TR2 + "".join(bases[(i >> s) & 3] for s in (6, 4, 2, 0)) + _FLANK for i in range(100)]
    inputs = TransTermHPInput(sequences=sequences)
    result = benchmark_twice(request, "transtermhp", lambda: run_transtermhp(inputs, TransTermHPConfig()))
    validate_output(result)
    assert len(result.results) == 100
