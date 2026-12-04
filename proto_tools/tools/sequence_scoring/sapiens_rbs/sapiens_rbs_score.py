"""SAPIENs uASPIre RBS strength prediction (Hollerer, Papaxanthos et al. 2020 ResNet ensemble)."""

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

logger = logging.getLogger(__name__)

# The uASPIre library randomizes 17 nt of the RBS; the models take exactly that window.
SAPIENS_RBS_LENGTH = 17
_ACGT = re.compile(r"^[ACGTacgt]+$")


# ============================================================================
# Data Models
# ============================================================================
class SapiensRBSPrediction(BaseModel):
    """SAPIENs prediction for one 17 nt RBS.

    Attributes:
        sequence_id (str): Positional ID of the input sequence (``seq_0``, ``seq_1``, ...).
        strength (float): Predicted RBS strength, the normalized integral of the uASPIre flipping
            profile (IFP480) on a 0 to 1 scale.
        uncertainty (float): Standard deviation of the ensemble's Beta predictive distribution.
    """

    sequence_id: str = Field(title="Sequence ID", description="Positional ID of the input sequence")
    strength: float = Field(
        title="Strength",
        description="Predicted RBS strength (normalized uASPIre flipping integral, 0 to 1)",
    )
    uncertainty: float = Field(
        title="Uncertainty",
        description="Standard deviation of the ensemble's Beta predictive distribution",
    )


# Input:
class SapiensRBSScoreInput(BaseToolInput):
    """Input for SAPIENs RBS strength prediction.

    Attributes:
        sequences (list[str]): 17 nt RBS sequences (ACGT), the variable region of the uASPIre library.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="17 nt RBS sequences (ACGT): the randomized region of the uASPIre library",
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
    def validate_sequences(cls, value: list[str]) -> list[str]:
        """Require exactly 17 nt of ACGT, the only input the models were trained on."""
        for i, seq in enumerate(value):
            if len(seq) != SAPIENS_RBS_LENGTH or not _ACGT.match(seq):
                raise ValueError(
                    f"sapiens-rbs-score: sequence {i} must be exactly {SAPIENS_RBS_LENGTH} nt of A, C, G and T "
                    f"(got {len(seq)} nt)."
                )
        return [seq.upper() for seq in value]


# Output:
class SapiensRBSScoreOutput(BaseToolOutput):
    """Output from SAPIENs RBS strength prediction.

    Attributes:
        results (list[SapiensRBSPrediction]): Per-sequence predictions, in input order.
    """

    results: list[SapiensRBSPrediction] = Field(
        default_factory=list,
        title="Results",
        description="Per-sequence RBS strength predictions, in input order",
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
class SapiensRBSScoreConfig(BaseConfig):
    """Configuration for SAPIENs RBS strength prediction.

    Attributes:
        batch_size (int): Sequences per forward pass of each ensemble member. Default 1024.
    """

    batch_size: int = ConfigField(
        title="Batch Size",
        default=1024,
        ge=1,
        include_in_key=False,
        description="Sequences per forward pass of each ensemble member; does not change predictions",
    )


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Two 17 nt RBS variants: one with a strong Shine-Dalgarno core, one without."""
    return SapiensRBSScoreInput(sequences=["TTTAAGAAGGAGATATA", "TTTACCACTTCCATATA"])


@tool(
    key="sapiens-rbs-score",
    label="SAPIENs uASPIre RBS Strength",
    category="sequence_scoring",
    input_class=SapiensRBSScoreInput,
    config_class=SapiensRBSScoreConfig,
    output_class=SapiensRBSScoreOutput,
    description="Predict E. coli RBS strength of 17 nt uASPIre RBS variants with the SAPIENs ResNet ensemble",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=100000,
    cacheable=True,
)
def run_sapiens_rbs_score(
    inputs: SapiensRBSScoreInput,
    config: SapiensRBSScoreConfig,
    instance: Any = None,
) -> SapiensRBSScoreOutput:
    """Predict the strength of 17 nt ribosome binding sites with the SAPIENs ensemble.

    SAPIENs (Sequence-Activity Prediction In Ensemble of Networks) averages ten residual CNNs,
    each predicting a Beta distribution over RBS strength, trained on ~300,000 RBS variants
    measured by uASPIre recombinase recording in E. coli. Returns the ensemble mean and the
    predictive standard deviation.

    Args:
        inputs (SapiensRBSScoreInput): 17 nt RBS sequences.
        config (SapiensRBSScoreConfig): Batch size.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        SapiensRBSScoreOutput: Per-sequence strength and uncertainty.

    Examples:
        >>> result = run_sapiens_rbs_score(
        ...     SapiensRBSScoreInput(sequences=["TTTAAGAAGGAGATATA"]),
        ...     SapiensRBSScoreConfig(),
        ... )
        >>> print(result.results[0].strength)
    """
    input_data = {"sequences": inputs.sequences, "batch_size": config.batch_size, "device": "cpu"}
    logger.debug("Dispatching %d sequences to the sapiens_rbs env", len(inputs.sequences))
    output_data = ToolInstance.dispatch("sapiens_rbs", input_data, instance=instance, config=config)

    results = [
        SapiensRBSPrediction(sequence_id=f"seq_{i}", strength=s, uncertainty=u)
        for i, (s, u) in enumerate(zip(output_data["strength"], output_data["uncertainty"], strict=True))
    ]
    return SapiensRBSScoreOutput(metadata={"num_sequences": len(inputs.sequences)}, results=results)
