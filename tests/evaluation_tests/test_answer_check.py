"""tests/evaluation_tests/test_answer_check.py.

Tests for the answer-check tool, one section per mode.
"""

import itertools
import json
import math
import random

import pytest
from pydantic import ValidationError

from proto_tools.tools.evaluation.answer import (
    AnswerCheckConfig,
    AnswerCheckInput,
    AnswerCheckOutput,
    run_answer_check,
)
from proto_tools.tools.evaluation.answer.scoring import parse_dot_bracket
from proto_tools.tools.tool_registry import ToolRegistry
from tests.tool_infra_tests.test_export_functionality import validate_output


def check(answer, label, sequence=None, **config) -> AnswerCheckOutput:
    """Run answer-check on one answer/label pair."""
    return run_answer_check(
        AnswerCheckInput(answer=answer, label=label, sequence=sequence),
        AnswerCheckConfig(**config),
    )


# ============================================================================
# Registry call path used by blackberry-llm's scorer
# ============================================================================


def test_registry_call_matches_scorer_contract():
    tool = ToolRegistry.get("answer-check")
    output = tool.function(
        tool.input_model(answer=["b", "a"], label=["a", "b", "c"]),
        tool.config_model(mode="set_f1"),
    )
    raw = output.model_dump(mode="json")
    assert raw["success"] is True
    assert raw["correct"] is False
    assert raw["score"] == pytest.approx(0.8)
    assert raw["details"]["precision"] == 1.0
    assert raw["details"]["recall"] == pytest.approx(2 / 3)
    json.dumps(raw)


# ============================================================================
# exact
# ============================================================================


@pytest.mark.parametrize(
    ("answer", "label", "correct"),
    [
        ("  Nucleus\n", "nucleus", True),
        ("cell   membrane", "Cell Membrane", True),
        ("cytoplasm", "nucleus", False),
        (3, 3.0, True),
        (3, 3.5, False),
        (True, True, True),
        (False, True, False),
    ],
)
def test_exact(answer, label, correct):
    result = check(answer, label, mode="exact")
    assert result.correct is correct
    assert result.score == float(correct)


def test_exact_case_sensitive_still_normalizes_whitespace():
    assert check("Nucleus", "nucleus", mode="exact", case_sensitive=True).correct is False
    assert check(" Nucleus ", "Nucleus", mode="exact", case_sensitive=True).correct is True


@pytest.mark.parametrize(
    ("answer", "label"),
    [("3", 3), (1, True), (True, 1), (None, "x"), (["a"], "a"), ({"a": 1}, "a")],
)
def test_exact_rejects_mismatched_or_unsupported_types(answer, label):
    with pytest.raises(TypeError):
        check(answer, label, mode="exact")


# ============================================================================
# choice
# ============================================================================


def test_choice_correct_wrong_and_outside_options():
    options = ["A", "B", "C", "D"]
    right = check("b", "B", mode="choice", options=options)
    assert (right.correct, right.details["in_options"]) == (True, True)
    wrong = check("C", "B", mode="choice", options=options)
    assert (wrong.correct, wrong.score, wrong.details["in_options"]) == (False, 0.0, True)
    outside = check("E", "B", mode="choice", options=options)
    assert (outside.correct, outside.details["in_options"]) == (False, False)


def test_choice_integer_options():
    assert check(2, 2, mode="choice", options=[1, 2, 3]).correct is True


def test_choice_requires_options():
    with pytest.raises(ValidationError, match="options"):
        AnswerCheckConfig(mode="choice")


def test_choice_label_must_be_an_option():
    with pytest.raises(ValueError, match="not one of the options"):
        check("A", "E", mode="choice", options=["A", "B"])


def test_choice_options_must_be_distinct_after_normalization():
    with pytest.raises(ValueError, match="distinct"):
        check("A", "A", mode="choice", options=["A", "a"])


def test_choice_rejects_non_scalar_answer():
    with pytest.raises(TypeError):
        check(["A"], "A", mode="choice", options=["A", "B"])


# ============================================================================
# set_f1
# ============================================================================


def test_set_f1_partial_overlap():
    result = check(["P1", "P2", "P9"], ["p1", "p2", "p3", "p4"], mode="set_f1")
    precision, recall = 2 / 3, 2 / 4
    assert result.correct is False
    assert result.details["precision"] == pytest.approx(precision)
    assert result.details["recall"] == pytest.approx(recall)
    assert result.score == pytest.approx(2 * precision * recall / (precision + recall))


def test_set_f1_ignores_duplicates_and_order():
    result = check([3, 1, 1, 2], [1, 2, 3], mode="set_f1")
    assert (result.correct, result.score, result.details["n_answer"]) == (True, 1.0, 3)


@pytest.mark.parametrize(
    ("answer", "label", "score", "correct"),
    [([], [], 1.0, True), ([], ["a"], 0.0, False), (["a"], [], 0.0, False)],
)
def test_set_f1_empty_sets(answer, label, score, correct):
    result = check(answer, label, mode="set_f1")
    assert (result.score, result.correct) == (score, correct)


@pytest.mark.parametrize(("answer", "label"), [("a", ["a"]), (["a"], "a"), ([True], [1]), ([1.5], [1]), ([None], [])])
def test_set_f1_rejects_wrong_types(answer, label):
    with pytest.raises(TypeError):
        check(answer, label, mode="set_f1")


# ============================================================================
# position_f1
# ============================================================================


def test_position_f1_exact_positions():
    result = check([10, 20, 30], [10, 20, 40], mode="position_f1")
    assert result.details["matched"] == 2
    assert result.score == pytest.approx(2 / 3)
    assert result.correct is False


def test_position_f1_tolerance_finds_maximum_matching():
    # Nearest-neighbour matching would pair 11 with 11 and leave 10 and 12 unmatched.
    result = check([10, 11], [11, 12], mode="position_f1", tol=1)
    assert result.details["matched"] == 2
    assert result.correct is True


def test_position_f1_each_label_matched_once():
    result = check([100, 101, 102], [101], mode="position_f1", tol=5)
    assert result.details["matched"] == 1
    assert result.details["precision"] == pytest.approx(1 / 3)
    assert result.details["recall"] == 1.0


def test_position_f1_match_keys():
    label = [{"position": 50, "strand": "+"}, {"position": 80, "strand": "-"}]
    answer = [{"position": 51, "strand": "+"}, {"position": 80, "strand": "+"}]
    result = check(answer, label, mode="position_f1", tol=1, match_keys=["strand"])
    assert result.details["matched"] == 1
    assert result.score == pytest.approx(0.5)


def test_position_f1_two_match_keys():
    label = [{"position": 5, "strand": "+", "label": "donor"}]
    assert (
        check(
            [{"position": 5, "strand": "+", "label": "Acceptor"}],
            label,
            mode="position_f1",
            match_keys=["strand", "label"],
        ).correct
        is False
    )
    assert (
        check(
            [{"position": 5, "strand": "+", "label": "DONOR"}],
            label,
            mode="position_f1",
            match_keys=["strand", "label"],
        ).correct
        is True
    )


def test_position_f1_rejects_bad_elements():
    with pytest.raises(TypeError, match="integers"):
        check([1.5], [1], mode="position_f1")
    with pytest.raises(TypeError, match="objects"):
        check([1], [1], mode="position_f1", match_keys=["strand"])
    with pytest.raises(ValueError, match="keys"):
        check([{"position": 1}], [{"position": 1, "strand": "+"}], mode="position_f1", match_keys=["strand"])
    with pytest.raises(ValidationError, match="position"):
        AnswerCheckConfig(mode="position_f1", match_keys=["position"])


# ============================================================================
# numeric
# ============================================================================


def test_numeric_absolute_tolerance():
    result = check(52.5, 50.0, mode="numeric", tol=3)
    assert result.correct is True
    assert result.details["absolute_error"] == pytest.approx(2.5)
    assert result.details["relative_error"] == pytest.approx(0.05)
    assert check(54, 50, mode="numeric", tol=3).correct is False


def test_numeric_tolerance_boundary_is_inclusive():
    assert check(1.5, 1.0, mode="numeric", tol=0.5).correct is True


def test_numeric_relative_tolerance():
    assert check(110, 100, mode="numeric", tol=0.1, tol_type="relative").correct is True
    assert check(111, 100, mode="numeric", tol=0.1, tol_type="relative").correct is False


def test_numeric_zero_label():
    result = check(0.0, 0, mode="numeric", tol=0.1, tol_type="relative")
    assert (result.correct, result.details["relative_error"]) == (True, None)
    assert check(0.01, 0, mode="numeric", tol=0.1, tol_type="relative").correct is False


def test_numeric_requires_tol():
    with pytest.raises(ValidationError, match="tol"):
        AnswerCheckConfig(mode="numeric")
    with pytest.raises(ValidationError):
        AnswerCheckConfig(mode="numeric", tol=-1)


@pytest.mark.parametrize(("answer", "label"), [("1.0", 1.0), (True, 1), (1, None), (math.inf, 1), (1, math.nan)])
def test_numeric_rejects_non_finite_or_non_numbers(answer, label):
    with pytest.raises((TypeError, ValueError)):
        check(answer, label, mode="numeric", tol=1)


# ============================================================================
# ranking
# ============================================================================


def test_ranking_known_values():
    result = check(["b", "a", "c"], ["a", "b", "c"], mode="ranking")
    assert result.score == pytest.approx(0.5)
    assert result.details["kendall"] == pytest.approx(1 / 3)
    assert result.correct is False
    reversed_ = check(["d", "c", "b", "a"], ["a", "b", "c", "d"], mode="ranking")
    assert reversed_.score == pytest.approx(-1.0)
    assert reversed_.details["kendall"] == pytest.approx(-1.0)


def test_ranking_identical_is_correct():
    result = check(["V1", "V2", "V3"], ["v1", "v2", "v3"], mode="ranking", k=2)
    assert (result.correct, result.score, result.details["top_k_overlap"]) == (True, 1.0, 1.0)


def _pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


def test_ranking_matches_brute_force_correlations():
    rng = random.Random(7)
    label = list(range(60))
    answer = label[:]
    rng.shuffle(answer)
    result = check(answer, label, mode="ranking")
    answer_rank = {item: i for i, item in enumerate(answer)}
    ranks = [answer_rank[item] for item in label]
    assert result.score == pytest.approx(_pearson(ranks, list(range(60))))
    sign = 0
    for i, j in itertools.combinations(range(60), 2):
        sign += 1 if ranks[i] < ranks[j] else -1
    assert result.details["kendall"] == pytest.approx(sign / (60 * 59 / 2))


def test_ranking_partial_overlap():
    result = check(["c", "a", "x"], ["a", "b", "c"], k=2, mode="ranking")
    assert result.details["n_common"] == 2
    assert result.details["missing"] == ["b"]
    assert result.details["extra"] == ["x"]
    assert result.score == pytest.approx(-1.0)
    assert result.details["top_k_overlap"] == pytest.approx(0.5)


def test_ranking_fewer_than_two_shared_ids():
    result = check(["a", "z"], ["a", "b"], mode="ranking")
    assert (result.score, result.details["spearman"], result.details["kendall"]) == (0.0, None, None)


def test_ranking_duplicate_answer_ids_are_invalid():
    result = check(["a", "A", "b"], ["a", "b"], mode="ranking")
    assert (result.correct, result.score, result.details["valid"]) == (False, 0.0, False)


def test_ranking_rejects_bad_label_or_k():
    with pytest.raises(ValueError, match="distinct"):
        check(["a"], ["a", "a"], mode="ranking")
    with pytest.raises(ValueError, match="exceeds"):
        check(["a", "b"], ["a", "b"], mode="ranking", k=3)
    with pytest.raises(TypeError):
        check("a b", ["a", "b"], mode="ranking")


# ============================================================================
# interval_iou
# ============================================================================


@pytest.mark.parametrize(
    ("answer", "label", "iou"),
    [([6, 15], [1, 10], 5 / 15), ([1, 5], [5, 9], 1 / 9), ([20, 30], [1, 10], 0.0), ([3, 3], [3, 3], 1.0)],
)
def test_interval_iou_inclusive_coordinates(answer, label, iou):
    result = check(answer, label, mode="interval_iou")
    assert result.score == pytest.approx(iou)
    assert result.correct is (answer == label)


def test_interval_iou_reversed_answer_is_invalid():
    result = check([10, 1], [1, 10], mode="interval_iou")
    assert (result.score, result.details["valid"]) == (0.0, False)


@pytest.mark.parametrize(
    ("answer", "label"), [([1, 2, 3], [1, 2]), ([1.0, 2], [1, 2]), ((1, 2), [1]), ([1, 2], [5, 1])]
)
def test_interval_iou_rejects_bad_shapes_and_labels(answer, label):
    with pytest.raises((TypeError, ValueError)):
        check(answer, label, mode="interval_iou")


# ============================================================================
# dot_bracket
# ============================================================================


def test_parse_dot_bracket_with_pseudoknot():
    assert parse_dot_bracket("((..[[..))..]]") == {(1, 10), (2, 9), (5, 14), (6, 13)}


@pytest.mark.parametrize("structure", ["(()", "())", "((x))", ".)(."])
def test_parse_dot_bracket_rejects_malformed(structure):
    with pytest.raises(ValueError):
        parse_dot_bracket(structure)


def test_dot_bracket_partial_pairs():
    result = check("(....)", "((..))", mode="dot_bracket")
    assert result.details["precision"] == 1.0
    assert result.details["recall"] == pytest.approx(0.5)
    assert result.score == pytest.approx(2 / 3)
    assert result.correct is False


def test_dot_bracket_identical_and_unpaired():
    assert check("((..))", "((..))", mode="dot_bracket").correct is True
    unpaired = check("......", "......", mode="dot_bracket")
    assert (unpaired.correct, unpaired.score) == (True, 1.0)


@pytest.mark.parametrize("answer", ["((...)", "((..)))", "((.x))"])
def test_dot_bracket_unusable_answer_is_invalid(answer):
    result = check(answer, "((..))", mode="dot_bracket")
    assert (result.correct, result.score, result.details["valid"]) == (False, 0.0, False)


def test_dot_bracket_canonical_only_drops_noncanonical_pairs():
    # Pair (2, 5) is G-A, so it is dropped from both structures; T reads as U.
    result = check("(....)", "((..))", sequence="GGTTAC", mode="dot_bracket", canonical_only=True)
    assert result.correct is True
    assert result.details["noncanonical_dropped"] == {"answer": 0, "label": 1}
    wobble = check("((..))", "((..))", sequence="GGAAUU", mode="dot_bracket", canonical_only=True)
    assert wobble.details["n_label_pairs"] == 2


def test_dot_bracket_canonical_only_needs_matching_sequence():
    with pytest.raises(ValueError, match="sequence"):
        check("((..))", "((..))", mode="dot_bracket", canonical_only=True)
    with pytest.raises(ValueError, match="length"):
        check("((..))", "((..))", sequence="GGAC", mode="dot_bracket", canonical_only=True)


def test_dot_bracket_rejects_bad_label_or_types():
    with pytest.raises(ValueError):
        check("((..))", "((..)", mode="dot_bracket")
    with pytest.raises(TypeError):
        check(["(", ")"], "()", mode="dot_bracket")


# ============================================================================
# Output export
# ============================================================================


def test_export_json(tmp_path):
    result = check([1, 10], [1, 10], mode="interval_iou")
    path = tmp_path / "out.json"
    result._export_output(str(path), "json")
    assert json.loads(path.read_text())["score"] == 1.0
    with pytest.raises(ValueError, match="Unsupported format"):
        result._export_output(str(tmp_path / "out"), "csv")


# ── Benchmark ─────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("answer-check")
@pytest.mark.slow
def test_answer_check_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark answer-check: 1000 calls per mode, plus one 100,000-ID ranking (cold + warm)."""
    import time

    rng = random.Random(0)
    label_ids = [f"id{i}" for i in range(100_000)]
    answer_ids = label_ids[:]
    rng.shuffle(answer_ids)
    structure = "((((....))))" * 50
    cases = [
        ({"answer": "Nucleus", "label": "nucleus"}, {"mode": "exact"}),
        ({"answer": "B", "label": "B"}, {"mode": "choice", "options": ["A", "B", "C", "D"]}),
        ({"answer": list(range(0, 200, 2)), "label": list(range(100))}, {"mode": "set_f1"}),
        ({"answer": list(range(0, 400, 4)), "label": list(range(1, 401, 4))}, {"mode": "position_f1", "tol": 1}),
        ({"answer": 4.2, "label": 4.0}, {"mode": "numeric", "tol": 0.5}),
        ({"answer": [5, 90], "label": [10, 100]}, {"mode": "interval_iou"}),
        ({"answer": structure, "label": structure}, {"mode": "dot_bracket"}),
    ]

    def runner() -> AnswerCheckOutput:
        for inputs, config in cases:
            parsed_inputs, parsed_config = AnswerCheckInput(**inputs), AnswerCheckConfig(**config)
            for _ in range(1000):
                run_answer_check(parsed_inputs, parsed_config)
        return check(answer_ids, label_ids, mode="ranking", k=100)

    t0 = time.perf_counter()
    _ = runner()
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = runner()
    warm = time.perf_counter() - t0
    request.node.user_properties.append(("cold_seconds", cold))
    request.node.user_properties.append(("warm_seconds", warm))

    validate_output(result)
    assert result.tool_id == "answer-check"
    assert result.details["n_common"] == 100_000
    assert -1.0 <= result.score <= 1.0
