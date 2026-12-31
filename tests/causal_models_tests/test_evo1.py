"""tests/causal_models_tests/test_evo1.py.

Tests for Evo1.
"""

import json
import math
import random

import numpy as np
import pytest

from proto_tools.tools.causal_models.evo1 import (
    Evo1Sample,
    Evo1SampleConfig,
    Evo1SampleInput,
    Evo1SampleOutput,
    Evo1ScoringConfig,
    Evo1ScoringInput,
    Evo1ScoringOutput,
    run_evo1_sample,
    run_evo1_score,
)
from proto_tools.tools.causal_models.shared_data_models import CausalModelScoringMetrics
from tests.conftest import benchmark_twice, make_persistent_fixture, random_dna_sequences
from tests.tool_infra_tests.test_export_functionality import validate_output

_persistent_tool = make_persistent_fixture("evo1")


def _make_mock_scoring_output():
    """Create a mock scoring output for testing."""
    scores = [
        CausalModelScoringMetrics(
            log_likelihood=-10.5,
            avg_log_likelihood=-1.05,
            perplexity=2.86,
        ),
        CausalModelScoringMetrics(
            log_likelihood=-12.3,
            avg_log_likelihood=-1.23,
            perplexity=3.42,
        ),
    ]
    return Evo1ScoringOutput(scores=scores)


# ── Sample output export ─────────────────────────────────────────────────────


def test_evo1_sample_export_fasta(tmp_path):
    scores = [
        CausalModelScoringMetrics(log_likelihood=-100.0, avg_log_likelihood=-1.0, perplexity=2.72),
        CausalModelScoringMetrics(log_likelihood=-150.0, avg_log_likelihood=-1.5, perplexity=4.48),
    ]
    output = Evo1SampleOutput(
        results=[
            Evo1Sample(sequence="ATCGATCG", metrics=scores[0]),
            Evo1Sample(sequence="GCTAGCTA", metrics=scores[1]),
        ]
    )
    output.export(name="test", export_path=tmp_path, file_format="fasta")
    fasta_file = tmp_path / "test.fasta"
    assert fasta_file.exists()
    content = fasta_file.read_text()
    assert ">seq_0" in content
    assert ">seq_1" in content
    assert "ATCGATCG" in content
    assert "GCTAGCTA" in content


def test_evo1_sample_export_json(tmp_path):
    scores = [CausalModelScoringMetrics(log_likelihood=-100.0, avg_log_likelihood=-1.0, perplexity=2.72)]
    output = Evo1SampleOutput(results=[Evo1Sample(sequence="ATCGATCG", metrics=scores[0])])
    output.export(name="test", export_path=tmp_path, file_format="json")
    json_file = tmp_path / "test.json"
    assert json_file.exists()
    data = json.loads(json_file.read_text())
    assert "sequences" in data
    assert data["sequences"] == ["ATCGATCG"]


def test_evo1_sample_export_txt(tmp_path):
    scores = [
        CausalModelScoringMetrics(log_likelihood=-100.0, avg_log_likelihood=-1.0, perplexity=2.72),
        CausalModelScoringMetrics(log_likelihood=-150.0, avg_log_likelihood=-1.5, perplexity=4.48),
    ]
    output = Evo1SampleOutput(
        results=[
            Evo1Sample(sequence="ATCGATCG", metrics=scores[0]),
            Evo1Sample(sequence="GCTAGCTA", metrics=scores[1]),
        ]
    )
    output.export(name="test", export_path=tmp_path, file_format="txt")
    txt_file = tmp_path / "test.txt"
    assert txt_file.exists()
    lines = txt_file.read_text().strip().split("\n")
    assert len(lines) == 2
    assert lines[0] == "ATCGATCG"
    assert lines[1] == "GCTAGCTA"


# ── Scoring output export ────────────────────────────────────────────────────


def test_evo1_scoring_export_csv(tmp_path):
    output = _make_mock_scoring_output()
    output.export(name="test", export_path=tmp_path, file_format="csv")
    csv_file = tmp_path / "test.csv"
    assert csv_file.exists()
    content = csv_file.read_text()
    assert "log_likelihood" in content
    assert "avg_log_likelihood" in content
    assert "perplexity" in content


def test_evo1_scoring_export_json(tmp_path):
    output = _make_mock_scoring_output()
    output.export(name="test", export_path=tmp_path, file_format="json")
    json_file = tmp_path / "test.json"
    assert json_file.exists()
    data = json.loads(json_file.read_text())
    assert isinstance(data, list)
    assert len(data) == 2
    assert "log_likelihood" in data[0]


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_evo1_sampler_only_picks_nucleotides():
    """The sampler evo's generation loop calls returns only ACGT, even when other tokens score highest.

    A space (32), the stop token (0, decoded as a space) and lowercase ``a`` (97) outscore the
    nucleotides. The check runs inside the evo1 env against the real ``evo`` package.
    """
    from proto_tools.utils import run_in_env

    code = (
        "import torch\n"
        "import evo.generation\n"
        "import inference\n"
        "inference.restrict_sampling_to_dna()\n"
        "torch.manual_seed(0)\n"
        "logits = torch.randn(256, 512)\n"
        "logits[:, [0, 32, 97]] = 50.0\n"
        "picked = set()\n"
        "for top_k, top_p, temperature in [(4, 1.0, 1.0), (1, 1.0, 1.0), (0, 0.9, 0.5), (8, 1.0, 2.0)]:\n"
        "    ids = evo.generation.sample(logits.clone(), top_k=top_k, top_p=top_p, temperature=temperature)\n"
        "    picked |= set(ids.tolist())\n"
        "print(''.join(sorted(chr(i) for i in picked)))\n"
    )
    output = run_in_env("evo1", code=code)
    assert set(output.strip().splitlines()[-1]) <= set("ACGT")


@pytest.mark.uses_gpu
def test_evo1_sample_tool():
    """Test the evo1 sampling tool end-to-end: inference, output structure, and export."""
    prompts = ["ATCG", "GCTA"]
    inputs = Evo1SampleInput(prompts=prompts)
    config = Evo1SampleConfig(
        model_name="evo-1-8k-base",
        max_new_tokens=50,
        temperature=1.0,
        top_k=4,
        verbose=False,
    )

    result = run_evo1_sample(inputs=inputs, config=config)
    validate_output(result)

    assert result.tool_id == "evo1-sample"
    assert result.metadata["model_name"] == "evo-1-8k-base"
    assert result.metadata["max_new_tokens"] == 50
    assert len(result.results) == 2
    assert all(sample.metrics is not None for sample in result.results)

    for seq in result.sequences:
        assert isinstance(seq, str) and len(seq) > 0
        invalid = set(seq) - set("ACGT")
        assert not invalid, f"Non-DNA characters in output: {invalid}"


@pytest.mark.uses_gpu
def test_evo1_sample_batched():
    """Test batched sampling over a prompt count that does not divide by batch_size.

    Prompts run past ``force_prompt_threshold`` so that generation prefills and then
    forces the prompt, the path on which a short trailing batch yields NaN scores.
    """
    random.seed(0)
    prompts = ["".join(random.choice("ACGT") for _ in range(130)) for _ in range(5)]
    inputs = Evo1SampleInput(prompts=prompts)
    config = Evo1SampleConfig(
        max_new_tokens=20,
        temperature=1.0,
        batch_size=2,
        verbose=False,
    )

    result = run_evo1_sample(inputs=inputs, config=config)
    validate_output(result)

    assert len(result.results) == 5
    assert all(sample.metrics is not None for sample in result.results)
    scores = [sample.metrics.log_likelihood for sample in result.results]
    assert all(math.isfinite(s) for s in scores), f"Non-finite log-likelihoods: {scores}"


@pytest.mark.uses_gpu
@pytest.mark.slow
def test_evo1_sample_prepend_prompt():
    """Test that prepend_prompt controls whether prompt is included."""
    prompt = "ATCGATCG"

    result_with = run_evo1_sample(
        inputs=Evo1SampleInput(prompts=[prompt]),
        config=Evo1SampleConfig(max_new_tokens=50, prepend_prompt=True, verbose=False),
    )
    assert result_with.sequences[0].startswith(prompt)

    result_without = run_evo1_sample(
        inputs=Evo1SampleInput(prompts=[prompt]),
        config=Evo1SampleConfig(max_new_tokens=50, prepend_prompt=False, verbose=False),
    )
    assert len(result_without.sequences[0]) > 0


@pytest.mark.uses_gpu
def test_evo1_score_tool():
    """Test evo1 scoring: output structure, metrics, batching, and consistency."""
    sequences = ["ATCGATCGATCG", "GCTAGCTAGCTA"]
    inputs = Evo1ScoringInput(sequences=sequences)
    config = Evo1ScoringConfig(
        model_name="evo-1-8k-base",
        return_logits=True,
        verbose=False,
    )

    result = run_evo1_score(inputs=inputs, config=config)
    validate_output(result)

    assert result.tool_id == "evo1-score"
    assert len(result.scores) == 2

    score = result.scores[0]
    expected_perplexity = np.exp(-score.avg_log_likelihood)
    np.testing.assert_allclose(score.perplexity, expected_perplexity, rtol=1e-5)

    assert score.logits is not None
    logits_arr = np.array(score.logits)
    assert logits_arr.shape == (len(sequences[0]), 512)
    assert score.vocab is not None
    assert len(score.vocab) == 512
    assert score.vocab[65] == "A"
    assert score.vocab[67] == "C"
    assert score.vocab[71] == "G"
    assert score.vocab[84] == "T"


@pytest.mark.uses_gpu
def test_evo1_score_batched():
    """Test batched scoring with batch_size=2 on 6 sequences."""
    sequences = ["ATCGATCGATCG", "GCTAGCTAGCTA", "AAAACCCCGGGG", "TTTTGGGGCCCC", "CCCCAAAATTTT", "GGGGTTTTAAAA"]
    inputs = Evo1ScoringInput(sequences=sequences)
    config = Evo1ScoringConfig(
        model_name="evo-1-8k-base",
        batch_size=2,
        return_logits=True,
        verbose=False,
    )

    result = run_evo1_score(inputs=inputs, config=config)
    validate_output(result)

    assert len(result.scores) == 6

    for score in result.scores:
        assert score.logits is not None


# ── Benchmarks ────────────────────────────────────────────────────────────────


def test_evo1_sample_input_normalizes_single_string():
    inp = Evo1SampleInput(prompts="ATCGATCG")
    assert isinstance(inp.prompts, list)
    assert len(inp.prompts) == 1
    assert inp.prompts[0] == "ATCGATCG"


@pytest.mark.benchmark("evo1-sample")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_evo1_sample_benchmark(request):
    """Benchmark evo1-sample: 20 DNA prompts x 1000 nt, generating 500 tokens each (cold + warm)."""
    prompts = random_dna_sequences(n=20, length=1000, seed=0)
    inputs = Evo1SampleInput(prompts=prompts)
    config = Evo1SampleConfig(
        model_name="evo-1-8k-base",
        max_new_tokens=500,
        temperature=1.0,
        batch_size=16,
        prepend_prompt=True,
        seed=0,
        verbose=False,
    )

    result = benchmark_twice(request, "evo1", lambda: run_evo1_sample(inputs=inputs, config=config))

    assert result.tool_id == "evo1-sample"
    assert len(result.sequences) == 20, "Should have 20 sampled sequences"
    for prompt, seq in zip(prompts, result.sequences, strict=True):
        assert isinstance(seq, str)
        assert seq.startswith(prompt), "prepend_prompt=True should return the prompt followed by the continuation"
        assert len(seq) > len(prompt), "Should have generated at least one token beyond the prompt"
        invalid = set(seq) - set("ACGT")
        assert not invalid, f"Non-DNA characters in output: {invalid}"


@pytest.mark.benchmark("evo1-score")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_evo1_score_benchmark(request):
    """Benchmark evo1-score: 30 DNA sequences x 4000 nt (cold + warm)."""
    sequences = random_dna_sequences(n=30, length=4000, seed=1)
    inputs = Evo1ScoringInput(sequences=sequences)
    config = Evo1ScoringConfig(
        model_name="evo-1-8k-base",
        batch_size=16,
        return_logits=True,
        verbose=False,
    )

    result = benchmark_twice(request, "evo1", lambda: run_evo1_score(inputs=inputs, config=config))

    assert result.tool_id == "evo1-score"
    assert len(result.scores) == 30
    for score in result.scores:
        assert score.logits is not None
        assert len(score.logits) == 4000
        assert len(score.logits[0]) == 512  # Evo1 byte-level vocab
