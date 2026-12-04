"""regLM yeast promoter expression scoring with the paper's Enformer-style regression oracles."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# The regression models were trained on 80 bp random promoter cores (Vaishnav et al. 2022 GPRA data,
# constant flanks removed, sequences of any other length dropped).
REGLM_SEQUENCE_LENGTH = 80

# Bundled checkpoint names: the two "separate" regression models from the regLM paper's Zenodo record,
# one per growth medium, downloaded by setup.sh. Any other model_checkpoint value is a local .ckpt path.
REGLM_BUNDLED_CHECKPOINTS: frozenset[str] = frozenset({"complex", "defined"})


class RegLMExpressionMetrics(Metrics):
    """Predicted promoter expression for one sequence.

    Metrics documented in ``metric_spec``:
        expression (float): Predicted expression in the training data's units.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "expression": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": None,
            "description": "Predicted promoter expression (Vaishnav et al. GPRA units, about 0-17).",
            "better_values_are": "context-dependent",
        }
    }
    primary_metric: str | None = Field(
        default="expression", title="Primary Metric", description="Primary ranking metric"
    )


class RegLMScoreInput(BaseToolInput):
    """Yeast promoter cores to score.

    Attributes:
        sequences (list[str]): 80 bp promoter cores (the variable region without the
            constant plasmid flanks). Lowercase is uppercased; only A, C, G and T are
            accepted. Lengths are checked at run time against ``pad_short_sequences``.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="80 bp yeast promoter cores (A/C/G/T, constant flanks excluded)",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_list(cls, value: Any) -> list[Any]:
        """Normalize a single sequence to a one-item batch."""
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return list(value)
        raise ValueError("sequences must be a sequence or a list of sequences")

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase and reject empty sequences or non-ACGT characters."""
        normalized = []
        for index, sequence in enumerate(sequences):
            seq = sequence.strip().upper()
            if not seq:
                raise ValueError(f"sequences[{index}] is empty")
            invalid = sorted(set(seq) - set("ACGT"))
            if invalid:
                raise ValueError(f"sequences[{index}] contains characters other than A, C, G, T: {invalid}")
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


class RegLMScoreConfig(BaseConfig):
    """regLM regression-oracle configuration.

    Attributes:
        model_checkpoint (str): ``"defined"`` (SC-Ura defined medium, the default) or
            ``"complex"`` (complex glucose medium), the bundled regLM regression
            models, or a path to your own ``reglm.regression.EnformerModel`` ``.ckpt``.
        pad_short_sequences (bool): Right-pad sequences shorter than 80 bp with ``N``,
            as upstream's ``SeqDataset`` does. Off by default, so any length other than
            80 bp is an error. Longer sequences are always rejected.
        batch_size (int): Sequences per forward pass.
    """

    model_checkpoint: str = ConfigField(
        title="Model Checkpoint",
        default="defined",
        description="Bundled medium model ('defined' or 'complex') or a path to a regLM regression .ckpt.",
        reload_on_change=True,
    )
    pad_short_sequences: bool = ConfigField(
        title="Pad Short Sequences",
        default=False,
        description="Right-pad sequences under 80 bp with N, as upstream SeqDataset does; else reject them.",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=128,
        ge=1,
        description="Sequences per forward pass; affects speed and memory only.",
        include_in_key=False,
    )

    @field_validator("model_checkpoint")
    @classmethod
    def validate_model_checkpoint(cls, value: str) -> str:
        """Reject an empty checkpoint name."""
        if not value.strip():
            raise ValueError("model_checkpoint must be 'defined', 'complex', or a path to a .ckpt file")
        return value

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local checkpoint path exists only on this machine."""
        if self.model_checkpoint not in REGLM_BUNDLED_CHECKPOINTS:
            return (
                f"model_checkpoint points to a local file not available on device='{device}'. "
                "Use 'defined' or 'complex', or run locally with device='cpu'."
            )
        return None


class RegLMScoreResult(BaseModel):
    """One scored promoter core.

    Attributes:
        sequence (str): Sequence as given (before any padding).
        sequence_length (int): Length of ``sequence``.
        padded (bool): Whether the sequence was right-padded with ``N`` to 80 bp.
        metrics (RegLMExpressionMetrics): Predicted expression.
    """

    sequence: str = Field(title="Sequence", description="Promoter core as given, before any padding")
    sequence_length: int = Field(title="Sequence Length", description="Length of the given sequence")
    padded: bool = Field(title="Padded", description="Whether the sequence was right-padded with N to 80 bp")
    metrics: RegLMExpressionMetrics = Field(title="Metrics", description="Predicted promoter expression")


class RegLMScoreOutput(BaseToolOutput):
    """Batch of regLM expression predictions.

    Attributes:
        results (list[RegLMScoreResult]): Per-sequence predictions, in input order.
        model_checkpoint (str): Checkpoint name or path that produced the predictions.
    """

    results: list[RegLMScoreResult] = Field(title="Results", description="Per-sequence expression predictions")
    model_checkpoint: str = Field(title="Model Checkpoint", description="Checkpoint name or path used")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> RegLMScoreResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[RegLMScoreResult]:  # type: ignore[override]
        """Iterate over per-sequence results."""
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
        """Export predictions as JSON or a flat CSV table."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json", include={"results", "model_checkpoint"}), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence", "sequence_length", "padded", "expression", "model_checkpoint"])
                for result in self.results:
                    writer.writerow(
                        [
                            result.sequence,
                            result.sequence_length,
                            result.padded,
                            result.metrics["expression"],
                            self.model_checkpoint,
                        ]
                    )
            return
        raise ValueError(f"Unsupported format: {file_format}")


def example_input() -> RegLMScoreInput:
    """Return two 80 bp promoter cores from the Vaishnav et al. defined-medium GPRA data."""
    return RegLMScoreInput(
        sequences=[
            "AGTACGCCCAGGATCGTTCCTTTGGGCTAAACACGGAGTGGGGGTCTGACTGACCTTTGGGTCTGCTAAATACTTGCAGG",
            "ATATAGATACTTTGGCGGCAAGTTGGTGGCGGTGGTTCTGCGGCTCCAGTGTCCATAGCTCAGAGTTGGTGTCAGGATTA",
        ]
    )


@tool(
    key="reglm-score",
    label="regLM Yeast Promoter Expression",
    category="sequence_scoring",
    input_class=RegLMScoreInput,
    config_class=RegLMScoreConfig,
    output_class=RegLMScoreOutput,
    metrics_class=RegLMExpressionMetrics,
    description="Predict yeast promoter expression in complex or defined medium with regLM's regression models",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=10000,
    cacheable=True,
)
def run_reglm_score(inputs: RegLMScoreInput, config: RegLMScoreConfig, instance: Any = None) -> RegLMScoreOutput:
    """Predict yeast promoter expression with a regLM Enformer-style regression model.

    Each bundled checkpoint is a single-task model for one growth medium, so one call returns
    one predicted expression value per sequence. Score both media with two calls.

    Args:
        inputs (RegLMScoreInput): 80 bp yeast promoter cores.
        config (RegLMScoreConfig): Checkpoint, padding and batching options.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        RegLMScoreOutput: One predicted expression value per sequence, in input order.

    Raises:
        ValueError: If a sequence is longer than 80 bp, or shorter while
            ``pad_short_sequences`` is off.

    Examples:
        >>> result = run_reglm_score(example_input(), RegLMScoreConfig(model_checkpoint="complex"))
        >>> [r.metrics["expression"] for r in result.results]
    """
    for index, sequence in enumerate(inputs.sequences):
        too_long = len(sequence) > REGLM_SEQUENCE_LENGTH
        if too_long or (len(sequence) < REGLM_SEQUENCE_LENGTH and not config.pad_short_sequences):
            hint = "" if too_long else "; set pad_short_sequences=True to N-pad it as upstream does"
            raise ValueError(
                f"sequences[{index}] is {len(sequence)} bp; regLM scores {REGLM_SEQUENCE_LENGTH} bp promoter cores{hint}"
            )

    logger.debug("Dispatching %d sequences to the reglm worker", len(inputs.sequences))
    payload = ToolInstance.dispatch(
        "reglm",
        {
            "operation": "score",
            "sequences": inputs.sequences,
            "seq_len": REGLM_SEQUENCE_LENGTH,
            "model_checkpoint": config.model_checkpoint,
            "batch_size": config.batch_size,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    scores = payload["scores"]
    if len(scores) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} regLM scores, got {len(scores)}")
    return RegLMScoreOutput(
        results=[
            RegLMScoreResult(
                sequence=sequence,
                sequence_length=len(sequence),
                padded=len(sequence) < REGLM_SEQUENCE_LENGTH,
                metrics=RegLMExpressionMetrics(expression=float(score)),
            )
            for sequence, score in zip(inputs.sequences, scores, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
        metadata={"model_checkpoint": config.model_checkpoint, "pad_short_sequences": config.pad_short_sequences},
    )
