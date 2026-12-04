"""Predict 5' UTR mean ribosome load with the Optimus 5-Prime CNNs (Sample et al., 2019)."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

Optimus5PrimeCheckpoint = Literal["main", "retrained_main", "varying_length"]
# Accepted UTR lengths per bundled checkpoint (inclusive), from the upstream training notebooks:
# the 50-nt models read exactly 50 nt; the varying-length model was trained on 25-100 nt UTRs.
OPTIMUS_5PRIME_LENGTHS: dict[str, tuple[int, int]] = {
    "main": (50, 50),
    "retrained_main": (50, 50),
    "varying_length": (25, 100),
}


# ============================================================================
# Data Models
# ============================================================================
# Input:
class Optimus5PrimeMRLInput(BaseToolInput):
    """5' UTR sequences to score.

    Attributes:
        sequences (list[str]): 5' UTRs written 5' to 3' and ending immediately
            upstream of the start codon, over A/C/G/T/N (U is read as T).
    """

    sequences: list[str] = InputField(
        title="5' UTRs",
        description="5' UTRs ending just before the start codon (A/C/G/T/N; U read as T)",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_list(cls, value: Any) -> list[Any]:
        """Normalize a single UTR to a one-item batch."""
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return list(value)
        raise ValueError("sequences must be a UTR or a list of UTRs")

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase, convert U to T, and reject characters outside A/C/G/T/N."""
        normalized = []
        for index, sequence in enumerate(sequences):
            utr = sequence.strip().upper().replace("U", "T")
            invalid = sorted(set(utr) - set("ACGTN"))
            if invalid:
                raise ValueError(f"sequences[{index}] contains characters outside A/C/G/T/U/N: {invalid}")
            normalized.append(utr)
        return normalized

    def __len__(self) -> int:
        return len(self.sequences)


# Config:
class Optimus5PrimeMRLConfig(BaseConfig):
    """Optimus 5-Prime configuration.

    Attributes:
        model_checkpoint (Optimus5PrimeCheckpoint): Bundled model: 'main' (50 nt, Figure 2),
            'retrained_main' (50 nt, retrained on the full library, Figure 4) or
            'varying_length' (25-100 nt).
    """

    model_checkpoint: Optimus5PrimeCheckpoint = ConfigField(
        title="Model / Checkpoint",
        default="main",
        description="'main' or 'retrained_main' (exactly 50 nt) or 'varying_length' (25-100 nt)",
        reload_on_change=True,
    )


class Optimus5PrimeMetrics(Metrics):
    """Optimus 5-Prime prediction."""

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "scaled_mrl": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted mean ribosome load in training-set standard units (z-score).",
            "better_values_are": "higher",
        }
    }
    primary_metric: str | None = Field(
        default="scaled_mrl", title="Primary Metric", description="Primary ranking metric"
    )
    scaled_mrl: float = Field(title="Scaled MRL", description="Predicted mean ribosome load as a z-score")


# Output:
class Optimus5PrimeMRLResult(BaseModel):
    """One scored 5' UTR.

    Attributes:
        sequence (str): The scored UTR (uppercase, T for U).
        metrics (Optimus5PrimeMetrics): Model prediction.
    """

    sequence: str = Field(title="5' UTR", description="Scored UTR (uppercase, T for U)")
    metrics: Optimus5PrimeMetrics = Field(title="Metrics", description="Optimus 5-Prime prediction")


class Optimus5PrimeMRLOutput(BaseToolOutput):
    """Batch of Optimus 5-Prime predictions.

    Attributes:
        results (list[Optimus5PrimeMRLResult]): One prediction per UTR, in input order.
        model_checkpoint (str): Checkpoint that produced the predictions.
    """

    results: list[Optimus5PrimeMRLResult] = Field(title="Results", description="Per-UTR predictions, in input order")
    model_checkpoint: str = Field(title="Model Checkpoint", description="Checkpoint that produced the predictions")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[Optimus5PrimeMRLResult]:  # type: ignore[override]
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return supported export formats."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default export format."""
        return "csv"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Export predictions as JSON or a flat CSV table."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence", "scaled_mrl", "model_checkpoint"])
                for result in self.results:
                    writer.writerow([result.sequence, result.metrics.scaled_mrl, self.model_checkpoint])
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Optimus5PrimeMRLInput:
    """Return two 50-nt UTRs: one with an out-of-frame upstream ATG, one without."""
    return Optimus5PrimeMRLInput(
        sequences=[
            "GGGACATCGTAGAGAGTCGTACTTACAACTTCCCTGGCTTCAGAACCACC",
            "GGGACATCGTAGAGAGTCGTACTTATGCCTTCCCTGGCTTCAGAACCACC",
        ]
    )


@tool(
    key="optimus-5prime-mrl",
    label="Optimus 5-Prime Mean Ribosome Load",
    category="sequence_scoring",
    input_class=Optimus5PrimeMRLInput,
    config_class=Optimus5PrimeMRLConfig,
    output_class=Optimus5PrimeMRLOutput,
    metrics_class=Optimus5PrimeMetrics,
    description="Predict 5' UTR mean ribosome load with the Optimus 5-Prime CNNs from Sample et al. 2019",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=50000,
    cacheable=True,
)
def run_optimus_5prime_mrl(
    inputs: Optimus5PrimeMRLInput,
    config: Optimus5PrimeMRLConfig,
    instance: Any = None,
) -> Optimus5PrimeMRLOutput:
    """Score 5' UTRs with an Optimus 5-Prime mean-ribosome-load model.

    Args:
        inputs (Optimus5PrimeMRLInput): 5' UTRs to score.
        config (Optimus5PrimeMRLConfig): Which bundled model to use.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        Optimus5PrimeMRLOutput: One standardized MRL prediction per UTR.

    Raises:
        ValueError: If a UTR's length is outside the selected model's range.

    Example:
        >>> result = run_optimus_5prime_mrl(Optimus5PrimeMRLInput(sequences=["A" * 50]))
        >>> result.results[0].metrics.scaled_mrl
    """
    low, high = OPTIMUS_5PRIME_LENGTHS[config.model_checkpoint]
    for index, sequence in enumerate(inputs.sequences):
        if not low <= len(sequence) <= high:
            raise ValueError(
                f"sequences[{index}] is {len(sequence)} nt; model_checkpoint={config.model_checkpoint!r} "
                f"accepts {low}-{high} nt"
            )
    logger.debug("Using standalone venv for Optimus 5-Prime scoring")
    payload = ToolInstance.dispatch(
        "optimus_5prime",
        {"sequences": inputs.sequences, "model_checkpoint": config.model_checkpoint, "device": "cpu"},
        instance=instance,
        config=config,
    )
    scores = payload["scaled_mrl"]
    if len(scores) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} Optimus 5-Prime scores, got {len(scores)}")
    return Optimus5PrimeMRLOutput(
        results=[
            Optimus5PrimeMRLResult(sequence=sequence, metrics=Optimus5PrimeMetrics(scaled_mrl=float(score)))
            for sequence, score in zip(inputs.sequences, scores, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
        metadata={"model_checkpoint": config.model_checkpoint, "num_sequences": len(inputs.sequences)},
    )
