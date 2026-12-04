"""Tests for TIGER Cas13d on-target guide scoring.

TIGER is user-staged under a single-user license (see the toolkit's SETUP.md), so the
integration tests are marked ``uses_env`` and skip cleanly when it is not staged. Nothing
here copies upstream code, constants or predictions.
"""

from pathlib import Path

import pytest

from proto_tools.tools.sequence_scoring.tiger import (
    TIGER_GUIDE_LENGTH,
    TIGER_TARGET_CONTEXT,
    TigerOnTargetConfig,
    TigerOnTargetInput,
    run_tiger_on_target,
)
from proto_tools.tools.tool_registry import ToolRegistry
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).resolve().parents[2] / "proto_tools/tools/sequence_scoring/tiger/standalone"
# Upstream's built-in test case: the first 50 nt of the EIF3B-003 CDS.
_EIF3B = "ATGCAGGACGCGGAGAACGTGGCGGTGCCCGAGGCGGCCGAGGAGCGCGC"
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _fake_guides(sequence: str) -> list[dict]:
    return [
        {
            "position": start + 1,
            "target_site": sequence[start : start + TIGER_GUIDE_LENGTH],
            "guide": sequence[start : start + TIGER_GUIDE_LENGTH].translate(_COMPLEMENT)[::-1],
            "lfc_estimate": -0.1,
            "guide_score": 0.5,
        }
        for start in range(TIGER_TARGET_CONTEXT - TIGER_GUIDE_LENGTH, len(sequence) - TIGER_GUIDE_LENGTH + 1)
    ]


# ── Validation ────────────────────────────────────────────────────────────────


def test_input_normalizes_uracil_and_case() -> None:
    assert TigerOnTargetInput(sequences=_EIF3B.lower().replace("t", "u")).sequences == [_EIF3B]


@pytest.mark.parametrize(("sequence", "message"), [("ACGN" * 7, "outside A/C/G/T/U"), ("A" * 25, "at least 26 nt")])
def test_input_rejects_bad_transcripts(sequence: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TigerOnTargetInput(sequences=[sequence])


def test_tool_is_local_only() -> None:
    assert ToolRegistry.get("tiger-on-target").local_only


def test_setup_never_downloads_tiger() -> None:
    setup = (_STANDALONE / "setup.sh").read_text()
    assert "proto_download_verified" not in setup
    assert "ASSET_NOT_AVAILABLE: tiger:weights" in setup
    for staged in ("tiger.py", "calibration_params.pkl", "scoring_params.pkl", "model/saved_model.pb"):
        assert f"[{staged}]=" in setup


def test_dispatch_and_typed_output(monkeypatch) -> None:
    import proto_tools.tools.sequence_scoring.tiger.tiger_on_target as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {"results": [_fake_guides(_EIF3B)]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_tiger_on_target(TigerOnTargetInput(sequences=_EIF3B), TigerOnTargetConfig())
    assert captured == {
        "toolkit": "tiger",
        "payload": {"operation": "on_target", "sequences": [_EIF3B], "device": "cpu"},
    }
    guides = output.results[0].guides
    assert len(guides) == len(_EIF3B) - TIGER_TARGET_CONTEXT + 1
    assert guides[0].position == 4


def test_wrong_guide_count_is_rejected(monkeypatch) -> None:
    import proto_tools.tools.sequence_scoring.tiger.tiger_on_target as module

    monkeypatch.setattr(
        module.ToolInstance,
        "dispatch",
        staticmethod(lambda *args, **kwargs: {"results": [_fake_guides(_EIF3B)[:-1]]}),
    )
    with pytest.raises(ValueError, match="guides for a 50-nt transcript"):
        run_tiger_on_target(TigerOnTargetInput(sequences=_EIF3B), TigerOnTargetConfig())


# ---------------------------------------------------------------------------
# Integration tests (skip unless TIGER is staged)


@pytest.mark.uses_env
def test_tiger_scores_every_guide_on_the_upstream_test_case() -> None:
    result = run_tiger_on_target(TigerOnTargetInput(sequences=[_EIF3B, _EIF3B[::-1]]), TigerOnTargetConfig())
    validate_output(result)
    for sequence, transcript in zip([_EIF3B, _EIF3B[::-1]], result.results, strict=True):
        assert len(transcript.guides) == len(sequence) - TIGER_TARGET_CONTEXT + 1
        for guide in transcript.guides:
            start = guide.position - 1
            assert guide.target_site == sequence[start : start + TIGER_GUIDE_LENGTH]
            assert guide.guide == guide.target_site.translate(_COMPLEMENT)[::-1]
            assert 0.0 <= guide.guide_score <= 1.0
    scores = [guide.guide_score for guide in result.results[0].guides]
    assert max(scores) - min(scores) > 0.01


@pytest.mark.benchmark("tiger-on-target")
@pytest.mark.slow
def test_tiger_on_target_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark TIGER on 20 distinct 500-nt transcripts (about 9,500 guides)."""
    bases = "ACGT"
    transcripts = ["".join(bases[(i * 7 + j * j + (j >> 3)) % 4] for j in range(500)) for i in range(20)]
    inputs = TigerOnTargetInput(sequences=transcripts)
    result = benchmark_twice(request, "tiger", lambda: run_tiger_on_target(inputs))
    validate_output(result)
    assert len(result.results) == len(transcripts)
