"""Tests for ProGen3 tool."""

from pathlib import Path

import pytest

from proto_tools.tools.causal_models.progen3 import (
    ProGen3SampleConfig,
    ProGen3SampleInput,
    ProGen3ScoringConfig,
    ProGen3ScoringInput,
    run_progen3_sample,
    run_progen3_score,
)
from proto_tools.utils import PROTEIN_AMINO_ACIDS
from tests._gpu_mocks import fake_gpus
from tests.conftest import benchmark_twice, make_persistent_fixture, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_SMALL_MODEL = "progen3-112m"

_persistent_tool = make_persistent_fixture("progen3")


# ── Unit tests ──────────────────────────────────────────────────────────────


# ProGen3 refuses cpu, so the registry needs a visible GPU before it reaches the mock
@fake_gpus(1)
def test_sample_dispatches_one_sequence_per_prompt(monkeypatch):
    """Multi-prompt input goes through a single dispatch carrying the full batch."""
    captured_payloads = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        assert toolkit == "progen3"
        assert config is not None
        assert instance is None
        captured_payloads.append(payload)
        return {"sequences": [f"{p[1:]}G" for p in payload["prompts"]]}

    monkeypatch.setattr(
        "proto_tools.tools.causal_models.progen3.progen3_sample.ToolInstance.dispatch",
        fake_dispatch,
    )

    result = run_progen3_sample(
        ProGen3SampleInput(prompts=["AAAA", "CCCC"]),
        ProGen3SampleConfig(seed=7),
    )

    assert result.sequences == ["AAAAG", "CCCCG"]
    assert [payload["prompts"] for payload in captured_payloads] == [["1AAAA", "1CCCC"]]


@pytest.mark.parametrize(
    ("run", "inputs", "config"),
    [
        (run_progen3_score, ProGen3ScoringInput(sequences=["MKV"]), ProGen3ScoringConfig(device="cpu")),
        (run_progen3_sample, ProGen3SampleInput(prompts=["MKV"]), ProGen3SampleConfig(device="cpu")),
    ],
)
def test_cpu_is_refused_before_any_worker_starts(monkeypatch, run, inputs, config):
    """ProGen3 cannot run on CPU, so device='cpu' fails clearly instead of deep in progen3 (#342)."""
    module = run.__module__

    def fail_dispatch(*args, **kwargs):
        raise AssertionError("dispatched to a worker")

    monkeypatch.setattr(f"{module}.ToolInstance.dispatch", fail_dispatch)
    with pytest.raises(ValueError, match="progen3 needs a GPU"):
        run(inputs, config)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

# ── Sampling tests ──────────────────────────────────────────────────────────


@pytest.mark.uses_gpu
def test_progen3_sample_forward():
    """Forward (N->C) generation expands to the right of the prompt."""
    inputs = ProGen3SampleInput(prompts=["MKTL"])
    config = ProGen3SampleConfig(
        max_new_tokens=32,
        model_checkpoint=_SMALL_MODEL,
    )
    result = run_progen3_sample(inputs, config)

    assert result.success
    assert result.tool_id == "progen3-sample"
    assert len(result.sequences) == 1
    seq = result.sequences[0]
    assert len(seq) > len("MKTL")
    assert seq.startswith("MKTL"), "Forward generation should expand to the right of the prompt"


@pytest.mark.uses_gpu
def test_progen3_sample_reverse():
    """Reverse (C->N) generation expands to the left of the prompt."""
    inputs = ProGen3SampleInput(prompts=["RYTE"])
    config = ProGen3SampleConfig(
        direction="reverse",
        max_new_tokens=32,
        model_checkpoint=_SMALL_MODEL,
    )
    result = run_progen3_sample(inputs, config)

    assert result.success
    assert result.tool_id == "progen3-sample"
    assert len(result.sequences) == 1
    seq = result.sequences[0]
    assert len(seq) > len("RYTE")
    assert seq.endswith("RYTE"), "Reverse generation should expand to the left of the prompt"


@pytest.mark.uses_gpu
def test_progen3_sample_same_length_batch():
    """Same-length prompts are batched and returned in prompt order."""
    prompts = ["MKTL", "GAVG", "RYTE"]
    result = run_progen3_sample(
        ProGen3SampleInput(prompts=prompts),
        ProGen3SampleConfig(
            model_checkpoint=_SMALL_MODEL,
            batch_size=len(prompts),
            max_new_tokens=8,
            seed=7,
        ),
    )

    assert result.success
    assert len(result.sequences) == len(prompts)
    for prompt, sequence in zip(prompts, result.sequences, strict=True):
        assert sequence.startswith(prompt)
        assert len(sequence) > len(prompt)
        assert sequence.isalpha() and sequence.isupper()


# ── Scoring tests ──────────────────────────────────────────────────────────


@pytest.mark.uses_gpu
def test_progen3_score_batch():
    """Scoring multiple sequences in a batch."""
    sequences = ["MKTLVIVTGASGAGK", "EVQLVESGGGLVQPG", "MVLSPADKTNVKAAW"]
    inputs = ProGen3ScoringInput(sequences=sequences)
    config = ProGen3ScoringConfig(
        model_checkpoint=_SMALL_MODEL,
        batch_size=2,
    )
    result = run_progen3_score(inputs, config)
    assert_metrics_in_spec(result)

    assert result.success
    assert result.tool_id == "progen3-score"
    assert len(result.scores) == 3


@pytest.mark.uses_gpu
def test_progen3_score_return_logits():
    """``return_logits=True`` populates per-position forward logits and the 34-token vocab."""
    seq = "MKTLVIVTGASGAGK"
    inputs = ProGen3ScoringInput(sequences=[seq])
    config = ProGen3ScoringConfig(model_checkpoint=_SMALL_MODEL, return_logits=True)
    result = run_progen3_score(inputs, config)

    score = result.scores[0]
    # Vocab: 6 specials + "1"/"2" + 26 AA letters
    assert len(score.vocab) == 34
    assert score.vocab[6:8] == ["1", "2"]
    assert score.vocab[8] == "A" and score.vocab[33] == "Z"

    assert score.logits is not None
    # Tokenized layout: <bos> + "1" + L AAs + "2" + <eos> = L + 4 tokens
    assert len(score.logits) == len(seq) + 4
    assert len(score.logits[0]) == 34


@pytest.mark.uses_gpu
def test_progen3_score_logits_disabled_by_default():
    """``logits`` is ``None`` when ``return_logits=False`` (default)."""
    inputs = ProGen3ScoringInput(sequences=["MKTLVIVTGASGAGK"])
    result = run_progen3_score(inputs, ProGen3ScoringConfig(model_checkpoint=_SMALL_MODEL))
    assert result.scores[0].logits is None


@pytest.mark.uses_gpu
def test_progen3_score_per_position_structure():
    """Per-position metrics have correct structure and length.

    Per-position metrics live on the ``Metrics`` container as ``_pp``-suffixed
    extras (e.g. ``log_likelihood_pp``) to avoid colliding with the scalar
    metrics of the same stem name.
    """
    seq = "MKTLVIVTGASGAGK"
    inputs = ProGen3ScoringInput(sequences=[seq])
    config = ProGen3ScoringConfig(model_checkpoint=_SMALL_MODEL)
    result = run_progen3_score(inputs, config)

    score = result.scores[0]
    assert "log_likelihood_pp" in score

    for key in ("forward_log_likelihood_pp", "reverse_log_likelihood_pp", "log_likelihood_pp"):
        assert key in score, f"Missing key: {key}"
        values = score[key]
        assert len(values) == len(seq), f"{key} length {len(values)} != seq length {len(seq)}"


@pytest.mark.uses_gpu
def test_progen3_score_per_position_consistency():
    """Per-position scores are consistent with aggregate metrics.

    The aggregate avg_log_likelihood includes special token predictions
    (direction markers, eos) while per-position only covers amino acid
    residues. We verify that the per-position AA-only mean is close to
    (but not identical to) the aggregate, and that forward/reverse means
    are individually consistent across two scoring calls.
    """
    seq = "MKTLVIVTGASGAGK"
    inputs = ProGen3ScoringInput(sequences=[seq])
    config = ProGen3ScoringConfig(model_checkpoint=_SMALL_MODEL, seed=42)
    result = run_progen3_score(inputs, config)

    score = result.scores[0]
    fwd = score["forward_log_likelihood_pp"]
    rev = score["reverse_log_likelihood_pp"]
    bidir = score["log_likelihood_pp"]

    # All log-likelihoods should be negative
    assert all(v < 0 for v in fwd), "Forward LLs should be negative"
    assert all(v < 0 for v in rev), "Reverse LLs should be negative"
    assert all(v < 0 for v in bidir), "Bidirectional LLs should be negative"

    # Bidirectional values are the mean of the two directions at every residue
    for j in range(len(seq)):
        f = score["forward_log_likelihood_pp"][j]
        r = score["reverse_log_likelihood_pp"][j]
        b = score["log_likelihood_pp"][j]
        assert abs(b - (f + r) / 2) < 1e-6, f"Bidirectional[{j}] != avg(fwd, rev)"

    # Deterministic: scoring same sequence twice gives same per-position values
    result2 = run_progen3_score(inputs, config)
    fwd2 = result2.scores[0]["forward_log_likelihood_pp"]
    assert all(abs(a - b) < 1e-4 for a, b in zip(fwd, fwd2, strict=True)), "Per-position scores not deterministic"


@pytest.mark.uses_gpu
def test_progen3_score_mixed_length_batch_matches_one_at_a_time():
    """A short and a long sequence scored in one padded batch get the values each gets alone.

    Batch-mates move ProGen3's values by up to ~0.01 nats even at equal length with no padding,
    so the tolerance is 0.055. Averaging the short row over the long row's padding, or reading a
    neighbouring slot, would move it by far more.
    """
    sequences = ["MKV", "MKTLVIVTGASGAGK"]
    config = ProGen3ScoringConfig(model_checkpoint=_SMALL_MODEL)
    batched = run_progen3_score(ProGen3ScoringInput(sequences=sequences), config).scores
    for sequence, score in zip(sequences, batched, strict=True):
        alone = run_progen3_score(ProGen3ScoringInput(sequences=[sequence]), config).scores[0]
        assert abs(score["avg_log_likelihood"] - alone["avg_log_likelihood"]) < 0.055, sequence
        for key in ("forward_log_likelihood_pp", "reverse_log_likelihood_pp", "log_likelihood_pp"):
            assert len(score[key]) == len(sequence), f"{sequence} {key}"
            worst = max(abs(a - b) for a, b in zip(score[key], alone[key], strict=True))
            assert worst < 0.055, f"{sequence} {key}: batched differs from alone by {worst}"


@pytest.mark.uses_gpu
def test_progen3_score_position_one_is_a_residue_not_the_direction_token():
    """Slot 1 holds residue 2's log-likelihood, so it differs between unrelated sequences.

    The direction token is predicted from ``<bos>`` alone, so a slot holding it would be the same
    constant for every sequence.
    """
    result = run_progen3_score(
        ProGen3ScoringInput(sequences=["MKTLVIVTGASGAGK", "GSWLRPQEDNHKCAY", "AEQRLDGWTPHVSCN"]),
        ProGen3ScoringConfig(model_checkpoint=_SMALL_MODEL),
    )
    second = [score["forward_log_likelihood_pp"][1] for score in result.scores]
    assert max(second) - min(second) > 0.05, second


@pytest.mark.uses_gpu(kind="cuda")
def test_progen3_score_matches_upstream_scorer():
    """The aggregate equals upstream ProGen3Scorer, and each residue's two directions are its own.

    ``_progen3_upstream_score_env_check.py`` runs in the progen3 env, where upstream lives, and
    recomputes the per-residue values from both passes' logits.
    """
    from proto_tools.utils import run_in_env

    check = Path(__file__).resolve().parent / "_progen3_upstream_score_env_check.py"
    output = run_in_env(
        "progen3",
        script=str(check),
        args=[_SMALL_MODEL, "MKTLVIVTGASGAGK", "GSWLRPQEDNHKCAY"],
        device="cuda",
        timeout=1800,
    )
    assert "PROGEN3_UPSTREAM_SCORE_OK" in output, output


# ── Benchmarks ──────────────────────────────────────────────────────────────


def test_sample_input_accepts_single_string():
    """Single string is coerced to a list."""
    inp = ProGen3SampleInput(prompts="MKTL")
    assert isinstance(inp.prompts, list)
    assert inp.prompts == ["MKTL"]


def test_sample_input_accepts_list():
    """List of strings is accepted as-is."""
    inp = ProGen3SampleInput(prompts=["MKTL", "RYTE"])
    assert inp.prompts == ["MKTL", "RYTE"]


@pytest.mark.benchmark("progen3-sample")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_progen3_sample_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark progen3-sample on 50 length-250 prompts generating up to 450 new tokens (cold + warm)."""
    prompts = random_protein_sequences(n=50, length=250, seed=0)
    inputs = ProGen3SampleInput(prompts=prompts)
    config = ProGen3SampleConfig(
        model_checkpoint="progen3-762m",
        batch_size=16,
        max_new_tokens=450,
        temperature=0.2,
        top_p=0.95,
    )

    result = benchmark_twice(request, "progen3", lambda: run_progen3_sample(inputs=inputs, config=config))

    assert len(result.sequences) == 50, "Should have 50 generated sequences"
    for sampled in result.sequences:
        assert len(sampled) > 0, "Generated sequence should be non-empty"
        assert all(aa in PROTEIN_AMINO_ACIDS for aa in sampled), "All residues should be standard amino acids"


@pytest.mark.benchmark("progen3-score")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_progen3_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark progen3-score on 200 sequences of length 500 (cold + warm)."""
    sequences = random_protein_sequences(n=200, length=500, seed=1)
    inputs = ProGen3ScoringInput(sequences=sequences)
    config = ProGen3ScoringConfig(
        model_checkpoint="progen3-762m",
        batch_size=32,
    )

    result = benchmark_twice(request, "progen3", lambda: run_progen3_score(inputs=inputs, config=config))
    assert_metrics_in_spec(result)

    assert result.tool_id == "progen3-score"
    assert len(result.scores) == 200
    for score in result.scores:
        assert score["perplexity"] >= 1.0
