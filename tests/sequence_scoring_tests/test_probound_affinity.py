"""Tests for the ProBound affinity scoring tool."""

import json

import pytest

from proto_tools.tools.sequence_scoring.probound import (
    ProBoundAffinityConfig,
    ProBoundAffinityInput,
    ProBoundAffinityOutput,
    ProBoundAffinityResult,
    run_probound_affinity,
)
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.tool_infra_tests.test_export_functionality import (
    validate_export_output,
    validate_output,
)

_persistent_tool = make_persistent_fixture("probound", gpu=False)

_FLANK = "ATGACCATGATTAC"
_CTCF_SITE = _FLANK + "CCACCAGGGGGCGC" + _FLANK
_CONTROL = _FLANK + "ACGTACGTACGTAC" + _FLANK


# ── Input / config validation ────────────────────────────────────────────


def test_input_single_sequence_normalization():
    assert ProBoundAffinityInput(sequences="ACGT").sequences == ["ACGT"]


def test_input_rejects_ambiguity_codes():
    with pytest.raises(ValueError, match="only A, C, G and T"):
        ProBoundAffinityInput(sequences=["ACGTN"])


def test_config_rejects_missing_model_file(tmp_path):
    with pytest.raises(ValueError, match="neither a MotifCentral fit ID nor an existing file"):
        ProBoundAffinityConfig(model_checkpoint=str(tmp_path / "missing.json"))


def test_config_local_model_is_remote_unsupported(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({}))
    config = ProBoundAffinityConfig(model_checkpoint=str(model))
    assert config.remote_unsupported_reason("modal") is not None
    assert ProBoundAffinityConfig().remote_unsupported_reason("modal") is None


# ── Export ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_output():
    return ProBoundAffinityOutput(results=[ProBoundAffinityResult(sequence_id="seq_0", affinity_sum=0.25)])


def test_export_csv(sample_output, tmp_path):
    sample_output.export(name="probound", export_path=str(tmp_path), file_format="csv")
    assert validate_export_output(tmp_path / "probound.csv")


def test_export_json(sample_output, tmp_path):
    sample_output.export(name="probound", export_path=str(tmp_path), file_format="json")
    assert validate_export_output(tmp_path / "probound.json")


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_probound_ctcf_site_outscores_control():
    """The CTCF core site scores far above a same-length control under the CTCF model."""
    result = run_probound_affinity(ProBoundAffinityInput(sequences=[_CTCF_SITE, _CONTROL]), ProBoundAffinityConfig())
    validate_output(result)
    site, control = (r.affinity_sum for r in result.results)
    assert site > 10 * control > 0


@pytest.mark.uses_env
def test_probound_mixed_lengths_and_duplicates_keep_input_order():
    """Sequences of different lengths and repeats map back to their input positions.

    The registry deduplicates repeated inputs and copies the first result, including its
    positional sequence_id, so only the scores are compared here.
    """
    sequences = [_CTCF_SITE, _CONTROL + "ACGT", _CTCF_SITE]
    result = run_probound_affinity(ProBoundAffinityInput(sequences=sequences), ProBoundAffinityConfig())
    validate_output(result)
    scores = [r.affinity_sum for r in result.results]
    assert len(result.results) == 3
    assert scores[0] == scores[2]
    assert scores[0] > scores[1]


@pytest.mark.uses_env
def test_probound_reverse_complement_scores_equal():
    """The affinity sum covers both strands, so a sequence and its reverse complement score the same."""
    reverse = _CTCF_SITE[::-1].translate(str.maketrans("ACGT", "TGCA"))
    result = run_probound_affinity(ProBoundAffinityInput(sequences=[_CTCF_SITE, reverse]), ProBoundAffinityConfig())
    forward_score, reverse_score = (r.affinity_sum for r in result.results)
    assert forward_score == pytest.approx(reverse_score, rel=1e-5)


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("probound-affinity")
@pytest.mark.slow
def test_probound_affinity_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark probound-affinity: 1,000 42 bp sequences under the CTCF model (cold + warm)."""
    bases = "ACGT"
    sequences = [_FLANK + "".join(bases[(i >> s) & 3] for s in range(0, 28, 2)) + _FLANK for i in range(1000)]
    inputs = ProBoundAffinityInput(sequences=sequences)
    result = benchmark_twice(request, "probound", lambda: run_probound_affinity(inputs, ProBoundAffinityConfig()))
    validate_output(result)
    assert len(result.results) == 1000
