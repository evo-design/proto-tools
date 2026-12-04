"""Tests for RibonanzaNet chemical reactivity prediction."""

import math
from pathlib import Path

import pytest

from proto_tools.tools.structure_prediction.ribonanzanet import (
    RIBONANZANET_BUNDLED_CHECKPOINTS,
    RibonanzaNetReactivityConfig,
    RibonanzaNetReactivityInput,
    run_ribonanzanet_reactivity,
)
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_TOOLKIT_DIR = Path(__file__).resolve().parents[2] / "proto_tools/tools/structure_prediction/ribonanzanet"
# GC hairpin: 9-bp stem closed by a GAAA tetraloop at positions 10-13.
_HAIRPIN = "GGGACGCGCGAAAGCGCGUCCC"


# ── Validation ────────────────────────────────────────────────────────────────


def test_input_normalizes_case_and_thymine() -> None:
    assert RibonanzaNetReactivityInput(sequences="ggtac").sequences == ["GGUAC"]


def test_input_rejects_non_rna_characters() -> None:
    with pytest.raises(ValueError, match="outside A/C/G/U/T"):
        RibonanzaNetReactivityInput(sequences=["GGNAC"])
    with pytest.raises(ValueError, match="is empty"):
        RibonanzaNetReactivityInput(sequences=["  "])


def test_local_checkpoint_is_rejected_remotely() -> None:
    assert RibonanzaNetReactivityConfig().remote_unsupported_reason("modal") is None
    reason = RibonanzaNetReactivityConfig(model_checkpoint="checkpoints/finetuned.pt").remote_unsupported_reason(
        "modal"
    )
    assert reason is not None
    assert "local path" in reason


def test_setup_fetches_every_bundled_checkpoint() -> None:
    setup = (_TOOLKIT_DIR / "standalone/setup.sh").read_text()
    inference = (_TOOLKIT_DIR / "standalone/inference.py").read_text()
    for name in RIBONANZANET_BUNDLED_CHECKPOINTS:
        assert f'"{name}":' in inference
    assert "RibonanzaNet.pt" in setup


def test_dispatch_and_typed_output(monkeypatch) -> None:
    import proto_tools.tools.structure_prediction.ribonanzanet.ribonanzanet_reactivity as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {"profiles": [{"reactivity_2a3": [0.1, 0.9, 0.2], "reactivity_dms": [0.0, 0.5, 0.1]}]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_ribonanzanet_reactivity(RibonanzaNetReactivityInput(sequences="GAC"), RibonanzaNetReactivityConfig())

    assert captured["toolkit"] == "ribonanzanet"
    assert captured["payload"]["sequences"] == ["GAC"]
    assert captured["payload"]["model_checkpoint"] == "ribonanzanet"
    assert output.results[0].reactivity_2a3 == [0.1, 0.9, 0.2]


def test_rejects_profile_of_wrong_length(monkeypatch) -> None:
    import proto_tools.tools.structure_prediction.ribonanzanet.ribonanzanet_reactivity as module

    monkeypatch.setattr(
        module.ToolInstance,
        "dispatch",
        staticmethod(lambda *a, **k: {"profiles": [{"reactivity_2a3": [0.1], "reactivity_dms": [0.1]}]}),
    )
    with pytest.raises(ValueError, match="length differs"):
        run_ribonanzanet_reactivity(RibonanzaNetReactivityInput(sequences="GAC"), RibonanzaNetReactivityConfig())


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_gpu
def test_ribonanzanet_hairpin_loop_is_more_reactive_than_stem() -> None:
    """The real model predicts a reactive GAAA loop and a protected GC stem."""
    result = run_ribonanzanet_reactivity(RibonanzaNetReactivityInput(sequences=[_HAIRPIN, "GGAAACC"]))

    validate_output(result)
    assert result.tool_id == "ribonanzanet-reactivity"
    profile = result.results[0]
    assert len(profile.reactivity_2a3) == len(profile.reactivity_dms) == len(_HAIRPIN)
    assert all(math.isfinite(v) for v in profile.reactivity_2a3 + profile.reactivity_dms)
    loop = profile.reactivity_2a3[9:13]
    stem = profile.reactivity_2a3[:9] + profile.reactivity_2a3[13:]
    assert sum(loop) / len(loop) > sum(stem) / len(stem)
    assert len(result.results[1].reactivity_2a3) == 7


@pytest.mark.uses_env
def test_ribonanzanet_cpu_matches_profile_shape() -> None:
    """CPU inference runs and returns one value per nucleotide."""
    result = run_ribonanzanet_reactivity(
        RibonanzaNetReactivityInput(sequences=_HAIRPIN), RibonanzaNetReactivityConfig(device="cpu")
    )
    assert len(result.results[0].reactivity_dms) == len(_HAIRPIN)


@pytest.mark.benchmark("ribonanzanet-reactivity")
@pytest.mark.slow
def test_ribonanzanet_reactivity_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark RibonanzaNet on 200 distinct 120-nt RNAs."""
    bases = "ACGU"
    cores = ["".join(bases[(index >> shift) & 3] for shift in (0, 2, 4, 6)) for index in range(200)]
    sequences = [("GGGAACGACUCGAGUAGAGUCG" + core * 25)[:120] for core in cores]
    inputs = RibonanzaNetReactivityInput(sequences=sequences)
    result = benchmark_twice(request, "ribonanzanet", lambda: run_ribonanzanet_reactivity(inputs))

    validate_output(result)
    assert len(result.results) == len(sequences)
