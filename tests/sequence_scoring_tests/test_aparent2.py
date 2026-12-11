"""Tests for APARENT2 polyadenylation cleavage prediction."""

import importlib.util
import sys
import typing
from pathlib import Path

import pytest

from proto_tools.tools.sequence_scoring.aparent2 import (
    APARENT2_WINDOW,
    ARRAY_CONSTRUCT_DOWNSTREAM,
    Aparent2CleavageConfig,
    Aparent2CleavageInput,
    Aparent2Library,
    build_window,
    run_aparent2_cleavage,
)
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_scoring/aparent2/standalone"
# PolyASite 2.0 cluster 1:6887898:+ (hg38), 120 nt in RNA sense; cleavage after nucleotide 50, AATAAA at 27-32.
_SITE = (
    "ACCGAATGTTACTAAAAATGAAATAGAATAAAGTGACCTACTCTTGCCTCATCCGGAGTTATTACGAAGGAGCTCCGCAGCCTGACTGAGCTC"
    "TGGAGAGCAGGGCTCTGTGCACACGCC"
)


@pytest.fixture
def run_module(monkeypatch):
    """Import standalone/run.py with the shipped standalone_helpers (only its encoder runs)."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("aparent2_run", _STANDALONE / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_dispatch(monkeypatch, hot_index: int, mass: float = 0.6) -> dict:
    """Make the worker return `mass` at window output index `hot_index` and the rest distal."""
    import proto_tools.tools.sequence_scoring.aparent2.aparent2_cleavage as module

    captured: dict = {}

    def fake(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        row = [0.0] * (APARENT2_WINDOW + 1)
        row[hot_index] = mass
        row[APARENT2_WINDOW] = 1.0 - mass
        return {"cleavage_probs": [row for _ in payload["windows"]]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake))
    return captured


# ── Validation ────────────────────────────────────────────────────────────────


def test_input_normalizes_uracil_case_and_length() -> None:
    assert Aparent2CleavageInput(sequences="acgu").sequences == ["ACGT"]
    with pytest.raises(ValueError, match="outside A/C/G/T/U/N"):
        Aparent2CleavageInput(sequences=["ACGX"])
    with pytest.raises(ValueError, match="reads 1-205 nt"):
        Aparent2CleavageInput(sequences=["A" * 206])


def test_build_window_pads_with_construct_or_zeros() -> None:
    window = build_window("ACGT", 3, "construct")
    assert window == "NNACGT" + ARRAY_CONSTRUCT_DOWNSTREAM[:199]
    assert build_window("ACGT", 1, "zeros") == "ACGT" + "N" * 201
    assert len(build_window("A" * 205, 1, "construct")) == APARENT2_WINDOW
    with pytest.raises(ValueError, match="ends at 206"):
        build_window("A" * 120, 87, "zeros")


def test_worker_and_setup_cover_checkpoints_and_libraries(run_module) -> None:
    setup = (_STANDALONE / "setup.sh").read_text()
    for filename in run_module.CHECKPOINTS.values():
        assert filename in setup
    assert set(run_module.CHECKPOINTS) == set(
        typing.get_args(Aparent2CleavageConfig.model_fields["model_checkpoint"].annotation)
    )
    assert list(typing.get_args(Aparent2Library)) == run_module.LIBRARIES


def test_encoder_zeroes_n(run_module) -> None:
    encoded = run_module.encode(["N" + "ACGT" * 51])
    assert encoded.shape == (1, APARENT2_WINDOW, 4)
    assert encoded[0, 0].sum() == 0
    assert encoded[0, 1].tolist() == [1, 0, 0, 0]
    with pytest.raises(ValueError, match="exactly 205"):
        run_module.encode(["ACGT"])


def test_output_maps_window_index_to_sequence_position(monkeypatch) -> None:
    # Output index j is cleavage after window nucleotide j; with window_start 11 that is sequence position j - 10.
    captured = _fake_dispatch(monkeypatch, hot_index=60)
    output = run_aparent2_cleavage(Aparent2CleavageInput(sequences=_SITE), Aparent2CleavageConfig(window_start=11))
    assert captured["toolkit"] == "aparent2"
    assert captured["payload"]["windows"] == [build_window(_SITE, 11, "construct")]
    assert captured["payload"]["library"] == "array"
    result = output.results[0]
    assert len(result.cleavage_probs) == len(_SITE)
    assert result.metrics.dominant_cleavage_pos == 50
    assert result.metrics.polya_usage == pytest.approx(0.6)
    assert result.distal_prob == pytest.approx(0.4)


def test_cleavage_in_padding_is_not_usage(monkeypatch) -> None:
    _fake_dispatch(monkeypatch, hot_index=150)
    result = run_aparent2_cleavage(Aparent2CleavageInput(sequences=_SITE)).results[0]
    assert result.metrics.polya_usage == 0.0


def test_full_window_omits_the_unmodelled_last_position(monkeypatch) -> None:
    _fake_dispatch(monkeypatch, hot_index=204)
    result = run_aparent2_cleavage(Aparent2CleavageInput(sequences="A" * 205)).results[0]
    assert len(result.cleavage_probs) == 204
    assert result.metrics.dominant_cleavage_pos == 204


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_aparent2_finds_the_annotated_site_and_needs_the_signal() -> None:
    """The PolyASite example is cleaved near position 50, and destroying its AATAAA lowers usage."""
    no_signal = _SITE.replace("AATAAA", "ACTCAA")
    result = run_aparent2_cleavage(Aparent2CleavageInput(sequences=[_SITE, no_signal]))
    validate_output(result)
    site, mutant = result.results
    assert abs(site.metrics.dominant_cleavage_pos - 50) <= 5
    assert sum(site.cleavage_probs) == pytest.approx(site.metrics.polya_usage)
    assert site.metrics.polya_usage + site.distal_prob <= 1.0 + 1e-6
    assert mutant.metrics.polya_usage < site.metrics.polya_usage


@pytest.mark.uses_env
def test_aparent2_scores_a_full_native_window() -> None:
    window = ("ACGT" * 52)[:APARENT2_WINDOW]
    result = run_aparent2_cleavage(
        Aparent2CleavageInput(sequences=window), Aparent2CleavageConfig(padding="zeros", library="simple")
    )
    assert len(result.results[0].cleavage_probs) == APARENT2_WINDOW - 1


@pytest.mark.benchmark("aparent2-cleavage")
@pytest.mark.slow
def test_aparent2_cleavage_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark APARENT2 on 1,000 distinct 120-nt 3' ends."""
    bases = "ACGT"
    seqs = [_SITE[:115] + "".join(bases[(i >> s) & 3] for s in (0, 2, 4, 6, 8)) for i in range(1_000)]
    inputs = Aparent2CleavageInput(sequences=seqs)
    result = benchmark_twice(request, "aparent2", lambda: run_aparent2_cleavage(inputs))
    validate_output(result)
    assert len(result.results) == len(seqs)
