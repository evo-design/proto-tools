"""REBECA CNN-LSTM prediction of E. coli protein expression from 30 nt 5' UTR sequences."""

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

# Every Flow-seq library the models were trained on has a 30 nt 5' UTR (utr_max_length: 30).
REBECA_UTR_LENGTH = 30
# kuo_all: pre-trained on all three Kuo et al. contexts (fepB, arti, dmsC); the paper fine-tunes it
# for the Bonde and Kosuri datasets. fepb: pre-trained on the fepB context alone; the paper
# fine-tunes it for arti and dmsC.
_BUNDLED_MODELS: frozenset[str] = frozenset({"kuo_all", "fepb"})
_UTR = re.compile(r"^[ACGTUacgtu]+$")


# ============================================================================
# Data Models
# ============================================================================
class RebecaPrediction(BaseModel):
    """REBECA prediction for one 5' UTR.

    Attributes:
        sequence_id (str): Positional ID of the input sequence (``seq_0``, ``seq_1``, ...).
        log_fluorescence (float): Predicted mean log-fluorescence of the reporter, in the units of
            the Kuo et al. Flow-seq data the model was pre-trained on (0 to 20 by construction).
    """

    sequence_id: str = Field(title="Sequence ID", description="Positional ID of the input sequence")
    log_fluorescence: float = Field(
        title="Log Fluorescence",
        description="Predicted mean log-fluorescence (Kuo et al. Flow-seq units, 0 to 20)",
    )


# Input:
class RebecaScoreInput(BaseToolInput):
    """Input for REBECA 5' UTR expression prediction.

    Attributes:
        sequences (list[str]): 30 nt 5' UTRs ending directly upstream of the start codon (ACGT or ACGU).
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="30 nt 5' UTRs ending just before the start codon (ACGT or ACGU)",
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
        """Require exactly 30 nt of A, C, G and T/U, the only input length the models were trained on."""
        for i, seq in enumerate(value):
            if len(seq) != REBECA_UTR_LENGTH or not _UTR.match(seq):
                raise ValueError(
                    f"rebeca-score: sequence {i} must be exactly {REBECA_UTR_LENGTH} nt of A, C, G and T/U "
                    f"(got {len(seq)} nt)."
                )
        return [seq.upper() for seq in value]


# Output:
class RebecaScoreOutput(BaseToolOutput):
    """Output from REBECA 5' UTR expression prediction.

    Attributes:
        results (list[RebecaPrediction]): Per-sequence predictions, in input order.
    """

    results: list[RebecaPrediction] = Field(
        default_factory=list,
        title="Results",
        description="Per-sequence expression predictions, in input order",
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
class RebecaScoreConfig(BaseConfig):
    """Configuration for REBECA 5' UTR expression prediction.

    Attributes:
        model_checkpoint (str): Bundled model (``kuo_all`` or ``fepb``) or a path to a custom
            ``.pth`` state dict of the same architecture. Default ``kuo_all``.
        batch_size (int): Sequences per forward pass. Default 1024.
    """

    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="kuo_all",
        reload_on_change=True,
        description="Bundled model ('kuo_all' or 'fepb') or a path to a custom .pth state dict",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=1024,
        ge=1,
        include_in_key=False,
        description="Sequences per forward pass; does not change predictions",
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local checkpoint file exists only on this machine, so no remote worker can read it."""
        if self.model_checkpoint not in _BUNDLED_MODELS:
            return (
                "model_checkpoint points to a local file. "
                f"Use a bundled model name ({', '.join(sorted(_BUNDLED_MODELS))}), or run locally with device='cpu'."
            )
        return None


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Two Kuo et al. arti-context test-set 5' UTRs, measured weak (1.67) and strong (11.7) log-fluorescence."""
    return RebecaScoreInput(sequences=["UUUGUUUCUAGAACCUCUUCCCAUUUAAGA", "UUUGUUUCUAGAACCUUAAGGAGGUUAAGA"])


@tool(
    key="rebeca-score",
    label="REBECA 5' UTR Expression",
    category="sequence_scoring",
    input_class=RebecaScoreInput,
    config_class=RebecaScoreConfig,
    output_class=RebecaScoreOutput,
    description="Predict E. coli protein expression (mean log-fluorescence) from 30 nt 5' UTRs with REBECA",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=100000,
    cacheable=True,
)
def run_rebeca_score(
    inputs: RebecaScoreInput,
    config: RebecaScoreConfig,
    instance: Any = None,
) -> RebecaScoreOutput:
    """Predict protein expression from 5' UTR sequence with the REBECA CNN-LSTM.

    REBECA (Gilliot and Gorochowski, 2024) is a convolutional + bidirectional LSTM network that
    predicts the mean log-fluorescence of a GFP reporter from the 30 nt 5' UTR upstream of its
    start codon. It was pre-trained on the Kuo et al. Flow-seq libraries of Shine-Dalgarno
    variants in E. coli and is meant to be fine-tuned for new contexts.

    Args:
        inputs (RebecaScoreInput): 30 nt 5' UTR sequences.
        config (RebecaScoreConfig): Checkpoint and batch size.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        RebecaScoreOutput: Per-sequence predicted mean log-fluorescence.

    Examples:
        >>> result = run_rebeca_score(
        ...     RebecaScoreInput(sequences=["UUUGUUUCUAGAACCUAACACCCUUUAAGA"]),
        ...     RebecaScoreConfig(),
        ... )
        >>> print(result.results[0].log_fluorescence)
    """
    input_data = {
        "sequences": inputs.sequences,
        "model_checkpoint": config.model_checkpoint,
        "batch_size": config.batch_size,
        "device": "cpu",
    }
    logger.debug("Dispatching %d sequences to the rebeca env", len(inputs.sequences))
    output_data = ToolInstance.dispatch("rebeca", input_data, instance=instance, config=config)

    results = [
        RebecaPrediction(sequence_id=f"seq_{i}", log_fluorescence=value)
        for i, value in enumerate(output_data["log_fluorescence"])
    ]
    return RebecaScoreOutput(
        metadata={"model_checkpoint": config.model_checkpoint, "num_sequences": len(inputs.sequences)},
        results=results,
    )
