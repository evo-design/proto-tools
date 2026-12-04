"""Predict toehold switch ON, OFF and ON-OFF with the Angenent-Mari et al. (2020) networks."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.sequence_scoring.toehold.shared_data_models import as_list, normalize_dna
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance

logger = logging.getLogger(__name__)

ToeholdAngenentMariCheckpoint = Literal["cnn", "mlp"]
# The pre-trained one-hot models read the dataset's seq_SwitchON_GFP column: GGG + 30-nt trigger
# + 20-nt loop1 + 30-nt switch + 11-nt loop2 + 6-nt stem1 + ATG + 9-nt stem2 + 26-nt linker
# + 10-nt post-linker = 148 nt.
ANGENENT_MARI_CONSTRUCT_LENGTH = 148


# ============================================================================
# Data Models
# ============================================================================
# Input:
class ToeholdAngenentMariInput(BaseToolInput):
    """Toehold switch constructs to score.

    Attributes:
        constructs (list[str]): 148-nt ON-state constructs (GGG, trigger, loop1, switch,
            loop2, stem1, ATG, stem2, linker, post-linker), over A/C/G/T (U is read as T).
    """

    constructs: list[str] = InputField(
        title="Constructs",
        description="148-nt ON-state constructs: GGG + trigger + loop1 + switch ... post-linker (A/C/G/T; U read as T)",
        min_length=1,
    )

    @field_validator("constructs", mode="before")
    @classmethod
    def normalize_list(cls, value: Any) -> list[Any]:
        """Normalize a single construct to a one-item batch."""
        return as_list(value, "constructs")

    @field_validator("constructs")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase, convert U to T, and require 148-nt A/C/G/T constructs."""
        return normalize_dna(sequences, ANGENENT_MARI_CONSTRUCT_LENGTH, "constructs")

    def __len__(self) -> int:
        return len(self.constructs)


# Config:
class ToeholdAngenentMariConfig(BaseConfig):
    """Angenent-Mari toehold model configuration.

    Attributes:
        model_checkpoint (ToeholdAngenentMariCheckpoint): Pre-trained one-hot network:
            'cnn' (1D CNN) or 'mlp' (multilayer perceptron).
    """

    model_checkpoint: ToeholdAngenentMariCheckpoint = ConfigField(
        title="Model / Checkpoint",
        default="cnn",
        description="Pre-trained one-hot network: 'cnn' (1D CNN) or 'mlp' (multilayer perceptron)",
        reload_on_change=True,
    )


# Output:
class ToeholdAngenentMariResult(BaseModel):
    """Predicted states of one construct, in the training data's quantile-scaled units.

    Attributes:
        sequence (str): The scored construct (uppercase, T for U).
        on (float): Predicted ON-state fluorescence, quantile-scaled to [0, 1].
        off (float): Predicted OFF-state fluorescence, quantile-scaled to [0, 1].
        on_off (float): Predicted ON-OFF difference, quantile-scaled to [0, 1].
    """

    sequence: str = Field(title="Construct", description="Scored 148-nt construct")
    on: float = Field(title="ON", description="Predicted ON state (quantile-scaled training units)")
    off: float = Field(title="OFF", description="Predicted OFF state (quantile-scaled training units)")
    on_off: float = Field(title="ON-OFF", description="Predicted ON-OFF (quantile-scaled training units)")


class ToeholdAngenentMariOutput(BaseToolOutput):
    """Batch of Angenent-Mari toehold predictions.

    Attributes:
        results (list[ToeholdAngenentMariResult]): One prediction per construct, in input order.
        model_checkpoint (str): Network that produced the predictions.
    """

    results: list[ToeholdAngenentMariResult] = Field(title="Results", description="Per-construct predictions")
    model_checkpoint: str = Field(title="Model Checkpoint", description="Network that produced the predictions")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[ToeholdAngenentMariResult]:  # type: ignore[override]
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
                writer.writerow(["sequence", "on", "off", "on_off", "model_checkpoint"])
                for r in self.results:
                    writer.writerow([r.sequence, r.on, r.off, r.on_off, self.model_checkpoint])
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
# Library constants from the Angenent-Mari dataset (identical in every row): GGG leader,
# loop1, linker and post-linker.
_GGG = "GGG"
_LOOP1 = "AACCAAACACACAAACGCAC"
_LINKER_POST = "AACCTGGCGGCAGCGCAAAAGATGCG" + "TAAAGGAGAA"


def example_input() -> ToeholdAngenentMariInput:
    """Return one synthetic construct: GGG, a 30-nt trigger, loop1, its switch and the library linker."""
    switch = "ACTCATTCAACCTATCCTTACACCTCAACTAACAGAGGAGAAGTTGAATGGTGAGGTGT"
    trigger = switch[:30].translate(str.maketrans("ACGT", "TGCA"))[::-1]
    return ToeholdAngenentMariInput(constructs=[_GGG + trigger + _LOOP1 + switch + _LINKER_POST])


@tool(
    key="toehold-angenentmari",
    label="Toehold Switch ON/OFF (Angenent-Mari 2020)",
    category="sequence_scoring",
    input_class=ToeholdAngenentMariInput,
    config_class=ToeholdAngenentMariConfig,
    output_class=ToeholdAngenentMariOutput,
    description="Predict toehold switch ON, OFF and ON-OFF with the Angenent-Mari et al. 2020 one-hot networks",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["constructs"],
    iterable_output_field="results",
    max_chunk_size=50000,
    cacheable=True,
)
def run_toehold_angenentmari(
    inputs: ToeholdAngenentMariInput,
    config: ToeholdAngenentMariConfig,
    instance: Any = None,
) -> ToeholdAngenentMariOutput:
    """Score 148-nt toehold constructs with a pre-trained Angenent-Mari network.

    Args:
        inputs (ToeholdAngenentMariInput): Constructs to score.
        config (ToeholdAngenentMariConfig): Which pre-trained network to use.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        ToeholdAngenentMariOutput: Predicted ON, OFF and ON-OFF per construct.

    Example:
        >>> result = run_toehold_angenentmari(example_input())
        >>> result.results[0].on_off
    """
    logger.debug("Using standalone venv for the Angenent-Mari toehold networks")
    payload = ToolInstance.dispatch(
        "toehold",
        {
            "operation": "angenentmari",
            "sequences": inputs.constructs,
            "model_checkpoint": config.model_checkpoint,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    rows = payload["predictions"]
    if len(rows) != len(inputs.constructs):
        raise ValueError(f"Expected {len(inputs.constructs)} Angenent-Mari predictions, got {len(rows)}")
    return ToeholdAngenentMariOutput(
        results=[
            ToeholdAngenentMariResult(sequence=seq, on=float(on), off=float(off), on_off=float(on_off))
            for seq, (on, off, on_off) in zip(inputs.constructs, rows, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
        metadata={"model_checkpoint": config.model_checkpoint, "num_sequences": len(rows)},
    )
