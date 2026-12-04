"""Tests for Optimus 5-Prime mean ribosome load prediction."""

import importlib.util
import sys
from pathlib import Path

import pytest

from proto_tools.tools.sequence_scoring.optimus_5prime import (
    OPTIMUS_5PRIME_LENGTHS,
    Optimus5PrimeMRLConfig,
    Optimus5PrimeMRLInput,
    run_optimus_5prime_mrl,
)
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_scoring/optimus_5prime/standalone"
_NO_UATG = "GGGACATCGTAGAGAGTCGTACTTACAACTTCCCTGGCTTCAGAACCACC"
_UATG = "GGGACATCGTAGAGAGTCGTACTTATGCCTTCCCTGGCTTCAGAACCACC"


@pytest.fixture
def run_module(monkeypatch):
    """Import standalone/run.py with the shipped standalone_helpers (only its numpy encoder runs)."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("optimus_run", _STANDALONE / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Validation ────────────────────────────────────────────────────────────────


def test_input_normalizes_uracil_and_case() -> None:
    assert Optimus5PrimeMRLInput(sequences="acgu").sequences == ["ACGT"]
    with pytest.raises(ValueError, match="outside A/C/G/T/U/N"):
        Optimus5PrimeMRLInput(sequences=["ACGX"])


def test_length_must_fit_the_checkpoint() -> None:
    with pytest.raises(ValueError, match="accepts 50-50 nt"):
        run_optimus_5prime_mrl(Optimus5PrimeMRLInput(sequences="A" * 49), Optimus5PrimeMRLConfig())
    with pytest.raises(ValueError, match="accepts 25-100 nt"):
        run_optimus_5prime_mrl(
            Optimus5PrimeMRLInput(sequences="A" * 101), Optimus5PrimeMRLConfig(model_checkpoint="varying_length")
        )


def test_worker_and_setup_cover_every_checkpoint(run_module) -> None:
    setup = (_STANDALONE / "setup.sh").read_text()
    assert set(run_module.CHECKPOINTS) == set(OPTIMUS_5PRIME_LENGTHS)
    for name, (filename, length) in run_module.CHECKPOINTS.items():
        assert filename in setup
        assert OPTIMUS_5PRIME_LENGTHS[name][1] == length


def test_encoder_pads_varying_length_on_the_five_prime_side(run_module) -> None:
    encoded = run_module.encode(["ACGT" * 7 + "N"], 100)
    assert encoded.shape == (1, 100, 4)
    assert encoded[0, :71].sum() == 0  # 71 pad positions, then the 29-nt UTR
    assert encoded[0, 71].tolist() == [1, 0, 0, 0]
    assert encoded[0, -1].sum() == 0  # trailing N


def test_dispatch_and_typed_output(monkeypatch) -> None:
    import proto_tools.tools.sequence_scoring.optimus_5prime.optimus_5prime_mrl as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {"scaled_mrl": [0.5]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_optimus_5prime_mrl(Optimus5PrimeMRLInput(sequences=_NO_UATG), Optimus5PrimeMRLConfig())
    assert captured == {
        "toolkit": "optimus_5prime",
        "payload": {"sequences": [_NO_UATG], "model_checkpoint": "main", "device": "cpu"},
    }
    assert output.results[0].metrics.scaled_mrl == 0.5


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_optimus_upstream_atg_lowers_predicted_load() -> None:
    """An out-of-frame upstream ATG lowers predicted MRL on both 50-nt models."""
    for checkpoint in ("main", "retrained_main"):
        result = run_optimus_5prime_mrl(
            Optimus5PrimeMRLInput(sequences=[_NO_UATG, _UATG]), Optimus5PrimeMRLConfig(model_checkpoint=checkpoint)
        )
        validate_output(result)
        clean, uatg = (item.metrics.scaled_mrl for item in result.results)
        assert clean > uatg


@pytest.mark.uses_env
def test_optimus_varying_length_scores_short_and_long_utrs() -> None:
    utrs = [_NO_UATG[-25:], _NO_UATG * 2]
    result = run_optimus_5prime_mrl(
        Optimus5PrimeMRLInput(sequences=utrs), Optimus5PrimeMRLConfig(model_checkpoint="varying_length")
    )
    assert len(result.results) == 2
    assert result.model_checkpoint == "varying_length"


@pytest.mark.benchmark("optimus-5prime-mrl")
@pytest.mark.slow
def test_optimus_5prime_mrl_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark Optimus 5-Prime on 1,000 distinct 50-nt UTRs."""
    bases = "ACGT"
    utrs = [_NO_UATG[:45] + "".join(bases[(i >> s) & 3] for s in (0, 2, 4, 6, 8)) for i in range(1_000)]
    inputs = Optimus5PrimeMRLInput(sequences=utrs)
    result = benchmark_twice(request, "optimus_5prime", lambda: run_optimus_5prime_mrl(inputs))
    validate_output(result)
    assert len(result.results) == len(utrs)
