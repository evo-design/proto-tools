"""ProBound relative binding affinity of DNA sequences, scored with ProBoundTools."""

import logging
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    InputField,
    ToolInstance,
)
from proto_tools.utils.device import RemoteDevice

logger = logging.getLogger(__name__)

_DNA = re.compile(r"^[ACGTacgt]+$")
_FIT_ID = re.compile(r"^\d+$")

# MotifCentral fit 12715: human CTCF (18 bp mononucleotide model).
DEFAULT_MODEL = "12715"


# ============================================================================
# Data Models
# ============================================================================
class ProBoundAffinityResult(BaseModel):
    """ProBound affinity of one input sequence.

    Attributes:
        sequence_id (str): Positional ID of the input sequence (``seq_0``, ``seq_1``, ...).
        affinity_sum (float): Predicted relative affinity summed over every offset and both strands.
    """

    sequence_id: str = Field(title="Sequence ID", description="Positional ID of the input sequence")
    affinity_sum: float = Field(
        title="Affinity Sum",
        description="Predicted relative affinity summed over every offset and both strands",
    )


# Input:
class ProBoundAffinityInput(BaseToolInput):
    """Input for ProBound affinity scoring.

    Attributes:
        sequences (list[str]): DNA sequences to score (A, C, G, T).
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="DNA sequences to score (A, C, G, T only); lengths may differ",
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> Any:
        """Normalize a single sequence to a list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def validate_alphabet(cls, value: list[str]) -> list[str]:
        """Reject characters outside ACGT (see the Toolkit Notes on N)."""
        for i, seq in enumerate(value):
            if not _DNA.match(seq):
                raise ValueError(f"probound-affinity: sequence {i} must be non-empty and contain only A, C, G and T.")
        return value


# Output:
class ProBoundAffinityOutput(BaseToolOutput):
    """Output from ProBound affinity scoring.

    Attributes:
        results (list[ProBoundAffinityResult]): Per-sequence affinities, in input order.
    """

    results: list[ProBoundAffinityResult] = Field(
        default_factory=list,
        title="Results",
        description="Per-sequence affinity sums, in input order",
    )

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        import pandas as pd

        path = Path(export_path).with_suffix(f".{file_format}")
        df = pd.DataFrame([r.model_dump() for r in self.results])
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class ProBoundAffinityConfig(BaseConfig):
    """Configuration for ProBound affinity scoring.

    Attributes:
        model_checkpoint (str): A MotifCentral v1.0.0 fit ID (digits, e.g. ``"12715"`` for human
            CTCF) or a path to a ProBound scoring-model JSON file.
    """

    model_checkpoint: str = ConfigField(
        title="Model",
        default=DEFAULT_MODEL,
        reload_on_change=True,
        description="MotifCentral v1.0.0 fit ID (e.g. '12715', human CTCF) or a path to a scoring-model JSON",
    )

    @field_validator("model_checkpoint")
    @classmethod
    def validate_model_checkpoint(cls, value: str) -> str:
        """Require a fit ID or an existing local JSON file, so typos fail before dispatch."""
        if _FIT_ID.match(value):
            return value
        if not Path(value).expanduser().is_file():
            raise ValueError(
                f"probound-affinity: model_checkpoint {value!r} is neither a MotifCentral fit ID nor an existing file."
            )
        return str(Path(value).expanduser().resolve())

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local scoring-model file is not present on a remote worker."""
        if not _FIT_ID.match(self.model_checkpoint):
            return (
                "model_checkpoint points to a local model file not available on a remote device. "
                "Use a MotifCentral fit ID, or run locally with device='cpu'."
            )
        return None


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """A consensus CTCF core site between two 14 bp flanks, and a same-length control without it."""
    flank = "ATGACCATGATTAC"
    return ProBoundAffinityInput(sequences=[flank + "CCACCAGGGGGCGC" + flank, flank + "ACGTACGTACGTAC" + flank])


@tool(
    key="probound-affinity",
    label="ProBound Binding Affinity",
    category="sequence_scoring",
    input_class=ProBoundAffinityInput,
    config_class=ProBoundAffinityConfig,
    output_class=ProBoundAffinityOutput,
    description="Score DNA sequences with a ProBound transcription factor affinity model (MotifCentral or file)",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=10000,
    cacheable=True,
)
def run_probound_affinity(
    inputs: ProBoundAffinityInput,
    config: ProBoundAffinityConfig,
    instance: Any = None,
) -> ProBoundAffinityOutput:
    """Predict the relative binding affinity of DNA sequences under a ProBound model.

    Runs ProBoundTools ``bindingModeScores`` (sum): the model's free-energy matrix is slid over every offset
    on both strands and the resulting relative affinities are summed, giving a value
    proportional to equilibrium occupancy at low protein concentration.

    Args:
        inputs (ProBoundAffinityInput): DNA sequences to score.
        config (ProBoundAffinityConfig): The ProBound model to score with.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        ProBoundAffinityOutput: Per-sequence affinity sums.

    Examples:
        >>> result = run_probound_affinity(
        ...     ProBoundAffinityInput(sequences=["ATGACCATGATTACCCACCAGGGGGCGCATGACCATGATTAC"]),
        ...     ProBoundAffinityConfig(model_checkpoint="12715"),
        ... )
        >>> print(result.results[0].affinity_sum)
    """
    input_data = {
        "sequences": [s.upper() for s in inputs.sequences],
        "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
        "model_checkpoint": config.model_checkpoint,
        "device": "cpu",
    }
    logger.debug("Dispatching %d sequences to the probound env", len(inputs.sequences))
    output_data = ToolInstance.dispatch("probound", input_data, instance=instance, config=config)

    return ProBoundAffinityOutput(
        metadata={"model_checkpoint": config.model_checkpoint, "num_sequences": len(inputs.sequences)},
        results=[ProBoundAffinityResult(**r) for r in output_data["results"]],
    )
