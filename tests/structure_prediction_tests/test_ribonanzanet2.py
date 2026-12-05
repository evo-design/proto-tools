"""Tests for RibonanzaNet2 reactivity and secondary-structure prediction."""

import math
from pathlib import Path

import pytest

from proto_tools.tools.structure_prediction.ribonanzanet2 import (
    RIBONANZANET2_REACTIVITY_CHECKPOINTS,
    RIBONANZANET2_SS_CHECKPOINTS,
    RibonanzaNet2ReactivityConfig,
    RibonanzaNet2ReactivityInput,
    RibonanzaNet2SecondaryStructureConfig,
    RibonanzaNet2SecondaryStructureInput,
    run_ribonanzanet2_reactivity,
    run_ribonanzanet2_secondary_structure,
)
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_TOOLKIT_DIR = Path(__file__).resolve().parents[2] / "proto_tools/tools/structure_prediction/ribonanzanet2"
# GC hairpin: 9-bp stem (1-9 with 14-22) closed by a GAAA tetraloop at positions 10-13.
_HAIRPIN = "GGGACGCGCGAAAGCGCGUCCC"
_HAIRPIN_STEM = {(i, 23 - i) for i in range(1, 10)}


def _structure(dot_bracket: str, pairs: list[list[int]]) -> dict:
    return {
        "dot_bracket": dot_bracket,
        "base_pairs": pairs,
        "confidence": 0.9,
        "global_ef1": 0.8,
        "crossed_pair_ef1": None,
        "selected_model": "config_45.yaml.pt",
        "pair_probabilities": None,
    }


# ── Validation ────────────────────────────────────────────────────────────────


def test_input_normalizes_case_and_thymine() -> None:
    assert RibonanzaNet2ReactivityInput(sequences="ggtac").sequences == ["GGUAC"]
    assert RibonanzaNet2SecondaryStructureInput(sequences="ggtac").sequences == ["GGUAC"]


def test_input_rejects_non_rna_characters() -> None:
    with pytest.raises(ValueError, match="outside A/C/G/U/T"):
        RibonanzaNet2ReactivityInput(sequences=["GGNAC"])
    with pytest.raises(ValueError, match="is empty"):
        RibonanzaNet2SecondaryStructureInput(sequences=["  "])


def test_local_checkpoint_is_rejected_remotely() -> None:
    assert RibonanzaNet2ReactivityConfig().remote_unsupported_reason("modal") is None
    assert RibonanzaNet2SecondaryStructureConfig().remote_unsupported_reason("modal") is None
    for config in (
        RibonanzaNet2ReactivityConfig(model_checkpoint="checkpoints/finetuned.bin"),
        RibonanzaNet2SecondaryStructureConfig(model_checkpoint="checkpoints/ss.pt"),
    ):
        reason = config.remote_unsupported_reason("modal")
        assert reason is not None
        assert "local path" in reason


def test_setup_checks_every_staged_checkpoint() -> None:
    setup = (_TOOLKIT_DIR / "standalone/setup.sh").read_text()
    inference = (_TOOLKIT_DIR / "standalone/inference.py").read_text()
    for name in RIBONANZANET2_REACTIVITY_CHECKPOINTS + RIBONANZANET2_SS_CHECKPOINTS:
        assert f'"{name}":' in inference
    assert "pytorch_model_fsdp.bin" in setup
    assert "ASSET_NOT_AVAILABLE: ribonanzanet2:weights" in setup
    assert "/ss/*.pt" in setup


def test_reactivity_dispatch_and_typed_output(monkeypatch) -> None:
    import proto_tools.tools.structure_prediction.ribonanzanet2.ribonanzanet2_reactivity as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {"profiles": [{"reactivity_2a3": [0.1, 0.9, 0.2], "reactivity_dms": [0.0, 0.5, 0.1]}]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_ribonanzanet2_reactivity(
        RibonanzaNet2ReactivityInput(sequences="GAC"), RibonanzaNet2ReactivityConfig()
    )

    assert captured["toolkit"] == "ribonanzanet2"
    assert captured["payload"]["operation"] == "predict_reactivity"
    assert captured["payload"]["model_checkpoint"] == "alpha"
    assert output.results[0].reactivity_2a3 == [0.1, 0.9, 0.2]


def test_reactivity_rejects_profile_of_wrong_length(monkeypatch) -> None:
    import proto_tools.tools.structure_prediction.ribonanzanet2.ribonanzanet2_reactivity as module

    monkeypatch.setattr(
        module.ToolInstance,
        "dispatch",
        staticmethod(lambda *a, **k: {"profiles": [{"reactivity_2a3": [0.1], "reactivity_dms": [0.1]}]}),
    )
    with pytest.raises(ValueError, match="length differs"):
        run_ribonanzanet2_reactivity(RibonanzaNet2ReactivityInput(sequences="GAC"), RibonanzaNet2ReactivityConfig())


def test_structure_dispatch_and_export(monkeypatch, tmp_path) -> None:
    import proto_tools.tools.structure_prediction.ribonanzanet2.ribonanzanet2_secondary_structure as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update(payload)
        return {"structures": [_structure("((....))", [[1, 8], [2, 7]])]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_ribonanzanet2_secondary_structure(
        RibonanzaNet2SecondaryStructureInput(sequences="GGAAAACC"),
        RibonanzaNet2SecondaryStructureConfig(theta=0.3),
    )

    assert captured["operation"] == "predict_structure"
    assert captured["theta"] == 0.3
    assert captured["model_checkpoint"] == "alpha-ss"
    assert output.results[0].base_pairs == [(1, 8), (2, 7)]
    output.export(name="structures", export_path=tmp_path, file_format="fasta")
    (fasta,) = tmp_path.glob("*.fasta")
    assert fasta.read_text().splitlines()[1:] == ["GGAAAACC", "((....))"]


def test_structure_rejects_wrong_length(monkeypatch) -> None:
    import proto_tools.tools.structure_prediction.ribonanzanet2.ribonanzanet2_secondary_structure as module

    monkeypatch.setattr(
        module.ToolInstance, "dispatch", staticmethod(lambda *a, **k: {"structures": [_structure("..", [])]})
    )
    with pytest.raises(ValueError, match="length differs"):
        run_ribonanzanet2_secondary_structure(RibonanzaNet2SecondaryStructureInput(sequences="GAC"))


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_gpu
def test_ribonanzanet2_hairpin_loop_is_more_reactive_than_stem() -> None:
    """The real model predicts a reactive GAAA loop and a protected GC stem."""
    result = run_ribonanzanet2_reactivity(RibonanzaNet2ReactivityInput(sequences=[_HAIRPIN, "GGAAACC"]))

    validate_output(result)
    assert result.tool_id == "ribonanzanet2-reactivity"
    profile = result.results[0]
    assert len(profile.reactivity_2a3) == len(profile.reactivity_dms) == len(_HAIRPIN)
    assert all(math.isfinite(v) for v in profile.reactivity_2a3 + profile.reactivity_dms)
    loop = profile.reactivity_2a3[9:13]
    stem = profile.reactivity_2a3[:9] + profile.reactivity_2a3[13:]
    assert sum(loop) / len(loop) > sum(stem) / len(stem)
    assert len(result.results[1].reactivity_2a3) == 7


@pytest.mark.uses_gpu
def test_ribonanzanet2_secondary_structure_finds_hairpin_stem() -> None:
    """The pairing ensemble recovers most of the GC hairpin's stem."""
    result = run_ribonanzanet2_secondary_structure(
        RibonanzaNet2SecondaryStructureInput(sequences=_HAIRPIN),
        RibonanzaNet2SecondaryStructureConfig(return_pair_probabilities=True),
    )

    validate_output(result)
    assert result.tool_id == "ribonanzanet2-secondary-structure"
    structure = result.results[0]
    assert len(structure.dot_bracket) == len(_HAIRPIN)
    assert len(_HAIRPIN_STEM & set(structure.base_pairs)) >= 7
    assert structure.confidence is not None and 0.5 < structure.confidence <= 1.0
    assert structure.pair_probabilities is not None and len(structure.pair_probabilities) == len(_HAIRPIN)


@pytest.mark.uses_env
def test_ribonanzanet2_cpu_reactivity_profile_shape() -> None:
    """CPU inference runs and returns one value per nucleotide."""
    result = run_ribonanzanet2_reactivity(
        RibonanzaNet2ReactivityInput(sequences=_HAIRPIN), RibonanzaNet2ReactivityConfig(device="cpu")
    )
    assert len(result.results[0].reactivity_dms) == len(_HAIRPIN)


def _benchmark_sequences(count: int) -> list[str]:
    """Return ``count`` distinct 120-nt RNAs with a shared 5' flank."""
    bases = "ACGU"
    cores = ["".join(bases[(index >> shift) & 3] for shift in (0, 2, 4, 6)) for index in range(count)]
    return [("GGGAACGACUCGAGUAGAGUCG" + core * 25)[:120] for core in cores]


@pytest.mark.benchmark("ribonanzanet2-reactivity")
@pytest.mark.slow
def test_ribonanzanet2_reactivity_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark RibonanzaNet2 reactivity on 200 distinct 120-nt RNAs."""
    inputs = RibonanzaNet2ReactivityInput(sequences=_benchmark_sequences(200))
    result = benchmark_twice(request, "ribonanzanet2", lambda: run_ribonanzanet2_reactivity(inputs))

    validate_output(result)
    assert len(result.results) == 200


@pytest.mark.benchmark("ribonanzanet2-secondary-structure")
@pytest.mark.slow
def test_ribonanzanet2_secondary_structure_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark the five-model RibonanzaNet2 structure ensemble on 50 distinct 120-nt RNAs."""
    inputs = RibonanzaNet2SecondaryStructureInput(sequences=_benchmark_sequences(50))
    result = benchmark_twice(request, "ribonanzanet2", lambda: run_ribonanzanet2_secondary_structure(inputs))

    validate_output(result)
    assert len(result.results) == 50
