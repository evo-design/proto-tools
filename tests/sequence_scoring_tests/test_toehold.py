"""Tests for the Valeri and Angenent-Mari toehold switch predictors (synthetic switches only)."""

import importlib.util
import sys
from pathlib import Path

import pytest

from proto_tools.tools.sequence_scoring.toehold import (
    ANGENENT_MARI_CONSTRUCT_LENGTH,
    VALERI_SWITCH_LENGTH,
    ToeholdAngenentMariConfig,
    ToeholdAngenentMariInput,
    ToeholdValeriConfig,
    ToeholdValeriInput,
    run_toehold_angenentmari,
    run_toehold_valeri,
)
from proto_tools.tools.sequence_scoring.toehold.toehold_angenentmari import example_input as am_example
from proto_tools.tools.sequence_scoring.toehold.toehold_valeri import example_input as valeri_example
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_scoring/toehold/standalone"
_SWITCH = valeri_example().switch_sequences[0]


@pytest.fixture
def run_module(monkeypatch):
    """Import standalone/run.py with the shipped standalone_helpers (only its numpy encoder runs)."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("toehold_run", _STANDALONE / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Validation ────────────────────────────────────────────────────────────────


def test_inputs_normalize_and_check_length() -> None:
    assert ToeholdValeriInput(switch_sequences=_SWITCH.lower().replace("t", "u")).switch_sequences == [_SWITCH]
    with pytest.raises(ValueError, match="exactly 59 nt"):
        ToeholdValeriInput(switch_sequences=[_SWITCH[:-1]])
    with pytest.raises(ValueError, match="exactly 148 nt"):
        ToeholdAngenentMariInput(constructs=[_SWITCH])
    with pytest.raises(ValueError, match="outside A/C/G/T/U"):
        ToeholdValeriInput(switch_sequences=["N" * VALERI_SWITCH_LENGTH])


def test_example_construct_is_well_formed() -> None:
    construct = am_example().constructs[0]
    assert len(construct) == ANGENENT_MARI_CONSTRUCT_LENGTH
    assert construct[53:112] == _SWITCH  # GGG + trigger + loop1 = 53 nt


def test_encoder_uses_sorted_acgt_columns(run_module) -> None:
    encoded = run_module.encode(["ACGT"])
    assert encoded.shape == (1, 4, 4)
    assert encoded[0].tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def test_setup_downloads_every_model(run_module) -> None:
    setup = (_STANDALONE / "setup.sh").read_text()
    for filename in [*run_module.MODELS.values(), run_module.VALERI_WEIGHTS]:
        assert f"/{filename}" in setup


def test_dispatch_and_typed_outputs(monkeypatch) -> None:
    import proto_tools.utils.tool_instance as tool_instance

    calls = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        calls.append((toolkit, payload))
        width = 2 if payload["operation"] == "valeri" else 3
        return {"predictions": [[0.1 * (i + 1) for i in range(width)] for _ in payload["sequences"]]}

    monkeypatch.setattr(tool_instance.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    valeri = run_toehold_valeri(valeri_example(), ToeholdValeriConfig())
    assert [r.on for r in valeri.results] == [0.1, 0.1]
    am = run_toehold_angenentmari(am_example(), ToeholdAngenentMariConfig(model_checkpoint="mlp"))
    assert am.results[0].on_off == pytest.approx(0.3)
    assert calls[1] == (
        "toehold",
        {
            "operation": "angenentmari",
            "sequences": am_example().constructs,
            "model_checkpoint": "mlp",
            "device": "cpu",
        },
    )


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_toehold_models_run_on_synthetic_switches() -> None:
    valeri = run_toehold_valeri(valeri_example())
    validate_output(valeri)
    assert len(valeri.results) == 2
    for checkpoint in ("cnn", "mlp"):
        am = run_toehold_angenentmari(am_example(), ToeholdAngenentMariConfig(model_checkpoint=checkpoint))
        validate_output(am)
        assert am.model_checkpoint == checkpoint
        assert -0.5 < am.results[0].on < 1.5


def _random_switches(count: int) -> list[str]:
    bases = "ACGT"
    return ["".join(bases[(i * 31 + j * 7 + (j * j >> 2)) % 4] for j in range(30)) + _SWITCH[30:] for i in range(count)]


@pytest.mark.benchmark("toehold-valeri")
@pytest.mark.slow
def test_toehold_valeri_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark the Valeri CNN on 1,000 synthetic switches."""
    inputs = ToeholdValeriInput(switch_sequences=_random_switches(1_000))
    result = benchmark_twice(request, "toehold", lambda: run_toehold_valeri(inputs))
    validate_output(result)
    assert len(result.results) == 1_000


@pytest.mark.benchmark("toehold-angenentmari")
@pytest.mark.slow
def test_toehold_angenentmari_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark the Angenent-Mari CNN on 1,000 synthetic constructs."""
    prefix, suffix = am_example().constructs[0][:53], am_example().constructs[0][112:]
    inputs = ToeholdAngenentMariInput(constructs=[prefix + s + suffix for s in _random_switches(1_000)])
    result = benchmark_twice(request, "toehold", lambda: run_toehold_angenentmari(inputs))
    validate_output(result)
    assert len(result.results) == 1_000
