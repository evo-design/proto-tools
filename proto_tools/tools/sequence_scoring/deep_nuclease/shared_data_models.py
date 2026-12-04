"""Shared output models for the DeepSpCas9 and Seq-deepCpf1 guide activity tools."""

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from proto_tools.utils import BaseToolOutput
from proto_tools.utils.tool_io import Metrics, MetricSpec


def normalize_contexts(value: Any) -> list[Any]:
    """Wrap a single context in a list."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return list(value)
    raise ValueError("sequences must be a context or a list of contexts")


def check_context(index: int, sequence: str, length: int) -> str:
    """Uppercase a context, read U as T, and check its length and alphabet.

    Args:
        index (int): Position of the context in the batch, for error messages.
        sequence (str): Raw context.
        length (int): Required context length.

    Returns:
        str: The normalized context.
    """
    context = sequence.upper().replace("U", "T")
    if len(context) != length:
        raise ValueError(f"sequences[{index}] must be exactly {length} nt; got {len(context)}")
    invalid = sorted(set(context) - set("ACGT"))
    if invalid:
        raise ValueError(f"sequences[{index}] contains non-canonical bases: {invalid}")
    return context


class GuideActivityMetrics(Metrics):
    """Predicted guide activity."""

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "score": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted indel frequency (%) at the target; not clipped to 0-100.",
            "better_values_are": "higher",
        }
    }
    primary_metric: str | None = Field(default="score", title="Primary Metric", description="Primary ranking metric")
    score: float = Field(title="Score", description="Predicted indel frequency (%) at the target")


class GuideActivityResult(BaseModel):
    """One scored target context.

    Attributes:
        sequence (str): Scored target context.
        protospacer (str): Guide protospacer within the context.
        pam (str): PAM within the context.
        metrics (GuideActivityMetrics): Predicted activity.
    """

    sequence: str = Field(title="Target Context", description="Scored target context")
    protospacer: str = Field(title="Protospacer", description="Guide protospacer within the context")
    pam: str = Field(title="PAM", description="PAM within the context")
    metrics: GuideActivityMetrics = Field(title="Metrics", description="Predicted guide activity")


class GuideActivityOutput(BaseToolOutput):
    """Batch of guide activity predictions.

    Attributes:
        results (list[GuideActivityResult]): Per-context predictions, in input order.
        model_name (str): Model that produced the scores.
    """

    results: list[GuideActivityResult] = Field(title="Results", description="Per-context predictions")
    model_name: str = Field(title="Model Name", description="Model that produced the scores")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[GuideActivityResult]:  # type: ignore[override]
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return supported export formats."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default export format."""
        return "json"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Export results as JSON or a flat CSV table."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence", "protospacer", "pam", "score", "model_name"])
                for result in self.results:
                    writer.writerow(
                        [result.sequence, result.protospacer, result.pam, result.metrics.score, self.model_name]
                    )
            return
        raise ValueError(f"Unsupported format: {file_format}")


def build_output(
    sequences: list[str], scores: list[float], model_name: str, protospacer: slice, pam: slice
) -> GuideActivityOutput:
    """Pair worker scores with their contexts.

    Args:
        sequences (list[str]): Validated contexts, in input order.
        scores (list[float]): Worker scores, one per context.
        model_name (str): Model label recorded on the output.
        protospacer (slice): Protospacer location within a context.
        pam (slice): PAM location within a context.

    Returns:
        GuideActivityOutput: Per-context predictions.
    """
    if len(scores) != len(sequences):
        raise ValueError(f"Expected {len(sequences)} scores, got {len(scores)}")
    return GuideActivityOutput(
        results=[
            GuideActivityResult(
                sequence=seq,
                protospacer=seq[protospacer],
                pam=seq[pam],
                metrics=GuideActivityMetrics(score=float(score)),
            )
            for seq, score in zip(sequences, scores, strict=True)
        ],
        model_name=model_name,
    )
