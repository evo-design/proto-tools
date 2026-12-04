"""Tests for CRISPRon guide efficiency scoring."""

import pytest

from proto_tools.tools.sequence_scoring.crispron import CRISPRonScoreConfig, CRISPRonScoreInput, run_crispron_score
from proto_tools.tools.sequence_scoring.crispron.crispron_score import example_input
from tests.conftest import benchmark_twice
from tests.tool_infra_tests.test_export_functionality import validate_output

_README_CONTEXTS = ["TGAACTTGAAAAGCAAAAAGAAACTGGCCA", "GTCAGTAGCATTTCTTCGAAAGTATGGCCA"]

# ── Validation ────────────────────────────────────────────────────────────────


def test_input_normalizes_and_validates_context() -> None:
    context = "tgaacuugaaaagcaaaaagaaacuggcca"
    assert CRISPRonScoreInput(sequences=context).sequences == [_README_CONTEXTS[0]]
    with pytest.raises(ValueError, match="exactly 30"):
        CRISPRonScoreInput(sequences="A" * 29)
    with pytest.raises(ValueError, match="non-canonical"):
        CRISPRonScoreInput(sequences="N" * 25 + "GGAAA")
    with pytest.raises(ValueError, match="NGG PAM"):
        CRISPRonScoreInput(sequences="A" * 30)


def test_dispatch_and_typed_output(monkeypatch) -> None:
    import proto_tools.tools.sequence_scoring.crispron.crispron_score as module

    captured = {}

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.update({"toolkit": toolkit, "payload": payload})
        return {"scores": [11.5, 37.1], "binding_energies": [20.1, 18.4]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    output = run_crispron_score(CRISPRonScoreInput(sequences=_README_CONTEXTS), CRISPRonScoreConfig())

    assert captured == {"toolkit": "crispron", "payload": {"sequences": _README_CONTEXTS, "device": "cpu"}}
    assert [r.metrics.score for r in output.results] == [11.5, 37.1]
    assert [r.binding_energy for r in output.results] == [20.1, 18.4]
    assert output.results[0].protospacer == "CTTGAAAAGCAAAAAGAAAC"
    assert output.results[0].pam == "TGG"


def test_rejects_missing_score(monkeypatch) -> None:
    import proto_tools.tools.sequence_scoring.crispron.crispron_score as module

    monkeypatch.setattr(
        module.ToolInstance, "dispatch", staticmethod(lambda *a, **k: {"scores": [], "binding_energies": []})
    )
    with pytest.raises(ValueError, match="Expected 1"):
        run_crispron_score(CRISPRonScoreInput(sequences=_README_CONTEXTS[0]), CRISPRonScoreConfig())


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_crispron_matches_the_upstream_readme_example() -> None:
    """The two contexts in the CRISPRon README score 11.48 and 37.06 (upstream prints two decimals)."""
    result = run_crispron_score(example_input(), CRISPRonScoreConfig())

    validate_output(result)
    assert result.tool_id == "crispron-score"
    scores = [r.metrics.score for r in result.results]
    assert scores == pytest.approx([11.48, 37.06], abs=0.0051)
    assert all(r.binding_energy > 0 for r in result.results)


@pytest.mark.benchmark("crispron-score")
@pytest.mark.slow
def test_crispron_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark CRISPRon on 1,000 valid, distinct 30-nt SpCas9 contexts."""
    bases = "ACGT"
    contexts = [
        "TGAACTTGAAAAGCAAAAA" + "".join(bases[(index >> shift) & 3] for shift in (8, 6, 4, 2, 0)) + "TGGCCA"
        for index in range(1_000)
    ]
    inputs = CRISPRonScoreInput(sequences=contexts)
    result = benchmark_twice(request, "crispron", lambda: run_crispron_score(inputs, CRISPRonScoreConfig()))

    validate_output(result)
    assert len(result.results) == len(contexts)
