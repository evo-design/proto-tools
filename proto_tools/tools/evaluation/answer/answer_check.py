"""Score an answer against a known label with one of eight deterministic comparison modes."""

import json
import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from proto_tools.tools.evaluation.answer.scoring import (
    score_choice,
    score_dot_bracket,
    score_exact,
    score_interval_iou,
    score_numeric,
    score_position_f1,
    score_ranking,
    score_set_f1,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    InputField,
)

logger = logging.getLogger(__name__)

AnswerCheckMode = Literal[
    "exact",
    "choice",
    "set_f1",
    "position_f1",
    "numeric",
    "ranking",
    "interval_iou",
    "dot_bracket",
]

# ============================================================================
# Data Models
# ============================================================================


class AnswerCheckInput(BaseToolInput):
    """Input for answer checking.

    Attributes:
        answer (Any): The answer to score, any JSON value; the mode fixes the expected shape.
        label (Any): The known correct value, same shape as ``answer``.
        sequence (str | None): Nucleotide sequence the structures refer to; ``dot_bracket``
            with ``canonical_only`` only.
    """

    answer: Any = InputField(
        title="Answer",
        description="Answer to score, any JSON value; its expected shape depends on the mode.",
        examples=["Nucleus", ["P04637", "P38398"], 4.2, "((..))"],
    )
    label: Any = InputField(
        title="Label",
        description="Known correct value, in the same shape as the answer.",
        examples=["nucleus", ["P04637"], 4.0, "((..))"],
    )
    sequence: str | None = InputField(
        default=None,
        title="Sequence",
        description="Sequence the dot-bracket structures fold; needed for canonical_only.",
        examples=["GGAAAC"],
    )


class AnswerCheckOutput(BaseToolOutput):
    """Output from answer checking.

    Attributes:
        correct (bool | None): Whether the answer counts as correct: exact agreement, or for
            ``numeric`` the error within ``tol``. ``None`` where correctness is not defined.
        score (float): Mode score in [-1, 1]: 1.0/0.0 for exact, choice and numeric; F1, IoU or
            Spearman otherwise.
        details (dict[str, Any]): Mode-specific metrics (precision, recall, errors, Kendall, ...).
    """

    correct: bool | None = Field(
        title="Correct",
        description="Whether the answer is correct; None where correctness is not defined.",
    )
    score: float = Field(
        title="Score",
        description="Mode score: 1/0 for exact, choice, numeric; F1, IoU or Spearman otherwise.",
    )
    details: dict[str, Any] = Field(
        title="Details",
        description="Mode-specific metrics such as precision, recall, errors or Kendall tau.",
    )

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "json"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format != "json":
            raise ValueError(f"Unsupported format: {file_format}")
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.model_dump(mode="json"), f, indent=2)


class AnswerCheckConfig(BaseConfig):
    """Configuration for answer checking.

    Attributes:
        mode (AnswerCheckMode): Comparison to run: ``exact``, ``choice``, ``set_f1``,
            ``position_f1``, ``numeric``, ``ranking``, ``interval_iou`` or ``dot_bracket``.
        options (list[str | int] | None): Allowed answers; required by ``choice``.
        tol (float | None): Tolerance: the error bound for ``numeric`` (required there) and the
            largest position offset for ``position_f1`` (default 0).
        tol_type (Literal['absolute', 'relative']): Whether ``numeric`` compares ``tol`` with the
            absolute or the relative error.
        k (int | None): Cut-off for the ``ranking`` top-k overlap.
        match_keys (list[str]): For ``position_f1``: keys such as ``strand`` or ``label`` that must
            agree for two positions to match; elements are then objects with ``position``.
        canonical_only (bool): For ``dot_bracket``: score only AU, GC and GU pairs (needs ``sequence``).
        case_sensitive (bool): Compare strings without lowercasing. Whitespace is always normalized.
    """

    mode: AnswerCheckMode = ConfigField(
        default="exact",
        title="Mode",
        description="Comparison mode, e.g. exact, choice, set_f1, numeric, ranking or dot_bracket.",
    )
    options: list[str | int] | None = ConfigField(
        default=None,
        title="Options",
        description="Allowed answers for choice mode.",
    )
    tol: float | None = ConfigField(
        default=None,
        ge=0,
        title="Tolerance",
        description="Error bound for numeric (required) or position offset for position_f1 (default 0).",
    )
    tol_type: Literal["absolute", "relative"] = ConfigField(
        default="absolute",
        title="Tolerance Type",
        description="Whether numeric compares tol with the absolute or the relative error.",
    )
    k: int | None = ConfigField(
        default=None,
        ge=1,
        title="Top K",
        description="Cut-off for the ranking top-k overlap.",
    )
    match_keys: list[str] = ConfigField(
        default_factory=list,
        title="Match Keys",
        description="position_f1 keys (e.g. strand, label) that must agree for positions to match.",
    )
    canonical_only: bool = ConfigField(
        default=False,
        title="Canonical Pairs Only",
        description="dot_bracket: score only AU, GC and GU pairs; requires the sequence input.",
    )
    case_sensitive: bool = ConfigField(
        default=False,
        title="Case Sensitive",
        description="Compare strings without lowercasing; whitespace is always normalized.",
    )

    @model_validator(mode="after")
    def _check_mode_fields(self) -> "AnswerCheckConfig":
        """Reject settings that the chosen mode requires but lacks, or that make no sense."""
        if self.mode == "choice" and not self.options:
            raise ValueError("mode 'choice' requires a non-empty options list")
        if self.mode == "numeric" and self.tol is None:
            raise ValueError("mode 'numeric' requires tol")
        if "position" in self.match_keys:
            raise ValueError("match_keys must not include 'position'")
        if len(set(self.match_keys)) != len(self.match_keys):
            raise ValueError("match_keys must be distinct")
        return self


# ============================================================================
# Tool Implementation
# ============================================================================


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return AnswerCheckInput(answer="Nucleus", label="nucleus")


@tool(
    key="answer-check",
    local_only="answer-check is a pure-Python comparison too cheap to be worth a remote deployment",
    label="Answer Check",
    category="evaluation",
    input_class=AnswerCheckInput,
    config_class=AnswerCheckConfig,
    output_class=AnswerCheckOutput,
    description="Score an answer against a known label: exact, choice, set/position F1, numeric error, ranking, IoU or base pairs",
    uses_gpu=False,
    example_input=example_input,
    cacheable=False,
)
def run_answer_check(
    inputs: AnswerCheckInput,
    config: AnswerCheckConfig,
    instance: Any = None,  # noqa: ARG001 — required by tool interface
) -> AnswerCheckOutput:
    """Score ``inputs.answer`` against ``inputs.label`` with the comparison ``config.mode`` selects.

    Wrong JSON types and malformed labels raise. A well-typed answer whose content is unusable
    (for example an unbalanced dot-bracket string) scores 0 with ``details["valid"] = False``.

    Args:
        inputs (AnswerCheckInput): The answer, the label, and an optional sequence.
        config (AnswerCheckConfig): Mode and its options.
        instance (Any): Unused; required by the tool interface.

    Returns:
        AnswerCheckOutput: ``correct``, ``score`` and mode-specific ``details``.
    """
    answer, label = inputs.answer, inputs.label
    mode = config.mode
    if mode == "exact":
        correct, score, details = score_exact(answer, label, config.case_sensitive)
    elif mode == "choice":
        correct, score, details = score_choice(answer, label, config.options, config.case_sensitive)
    elif mode == "set_f1":
        correct, score, details = score_set_f1(answer, label, config.case_sensitive)
    elif mode == "position_f1":
        tol = config.tol if config.tol is not None else 0.0
        correct, score, details = score_position_f1(answer, label, tol, config.match_keys, config.case_sensitive)
    elif mode == "numeric":
        correct, score, details = score_numeric(answer, label, config.tol, config.tol_type)
    elif mode == "ranking":
        correct, score, details = score_ranking(answer, label, config.k, config.case_sensitive)
    elif mode == "interval_iou":
        correct, score, details = score_interval_iou(answer, label)
    else:
        correct, score, details = score_dot_bracket(answer, label, inputs.sequence, config.canonical_only)
    return AnswerCheckOutput(metadata={"mode": mode}, correct=correct, score=score, details=details)
