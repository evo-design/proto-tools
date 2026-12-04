"""Predict toehold switch ON and OFF states with the Valeri et al. (2020) two-headed CNN."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.sequence_scoring.toehold.shared_data_models import as_list, normalize_dna
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, InputField, ToolInstance

logger = logging.getLogger(__name__)

# Valeri et al. read the 59-nt switch: 30-nt toehold/trigger-binding region, 11-nt loop with
# the RBS, 6-nt stem, ATG and 9-nt stem (the dataset's switch_sequence column).
VALERI_SWITCH_LENGTH = 59


# ============================================================================
# Data Models
# ============================================================================
# Input:
class ToeholdValeriInput(BaseToolInput):
    """Toehold switches to score.

    Attributes:
        switch_sequences (list[str]): 59-nt switch sequences (toehold through the
            second stem, ending 9 nt after the ATG), over A/C/G/T (U is read as T).
    """

    switch_sequences: list[str] = InputField(
        title="Switch Sequences",
        description="59-nt toehold switch sequences, toehold through the second stem (A/C/G/T; U read as T)",
        min_length=1,
    )

    @field_validator("switch_sequences", mode="before")
    @classmethod
    def normalize_list(cls, value: Any) -> list[Any]:
        """Normalize a single switch to a one-item batch."""
        return as_list(value, "switch_sequences")

    @field_validator("switch_sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase, convert U to T, and require 59-nt A/C/G/T switches."""
        return normalize_dna(sequences, VALERI_SWITCH_LENGTH, "switch_sequences")

    def __len__(self) -> int:
        return len(self.switch_sequences)


# Config:
class ToeholdValeriConfig(BaseConfig):
    """Valeri toehold CNN configuration (the published model has no user parameters)."""


# Output:
class ToeholdValeriResult(BaseModel):
    """Predicted ON and OFF states of one switch.

    Attributes:
        switch_sequence (str): The scored switch (uppercase, T for U).
        on (float): Predicted normalized ON-state GFP (the training data's 0-1 scale).
        off (float): Predicted normalized OFF-state GFP (the training data's 0-1 scale).
    """

    switch_sequence: str = Field(title="Switch Sequence", description="Scored 59-nt switch")
    on: float = Field(title="ON", description="Predicted normalized ON-state fluorescence (0-1 training scale)")
    off: float = Field(title="OFF", description="Predicted normalized OFF-state fluorescence (0-1 training scale)")


class ToeholdValeriOutput(BaseToolOutput):
    """Batch of Valeri toehold predictions.

    Attributes:
        results (list[ToeholdValeriResult]): One prediction per switch, in input order.
    """

    results: list[ToeholdValeriResult] = Field(title="Results", description="Per-switch predictions, in input order")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[ToeholdValeriResult]:  # type: ignore[override]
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
                writer.writerow(["switch_sequence", "on", "off"])
                for result in self.results:
                    writer.writerow([result.switch_sequence, result.on, result.off])
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> ToeholdValeriInput:
    """Return two synthetic 59-nt switches built on the library's RBS loop and ATG."""
    return ToeholdValeriInput(
        switch_sequences=[
            "ACTCATTCAACCTATCCTTACACCTCAACTAACAGAGGAGAAGTTGAATGGTGAGGTGT",
            "GTTGAGGTGTAAGGATAGGTTGAATGAGTAAACAGAGGAGATTCAACATGCCTTACACC",
        ]
    )


@tool(
    key="toehold-valeri",
    label="Toehold Switch ON/OFF (Valeri 2020)",
    category="sequence_scoring",
    input_class=ToeholdValeriInput,
    config_class=ToeholdValeriConfig,
    output_class=ToeholdValeriOutput,
    description="Predict toehold switch ON- and OFF-state fluorescence with the Valeri et al. 2020 CNN",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["switch_sequences"],
    iterable_output_field="results",
    max_chunk_size=50000,
    cacheable=True,
)
def run_toehold_valeri(
    inputs: ToeholdValeriInput,
    config: ToeholdValeriConfig,
    instance: Any = None,
) -> ToeholdValeriOutput:
    """Score 59-nt toehold switches with the Valeri et al. two-headed CNN.

    Args:
        inputs (ToeholdValeriInput): Switches to score.
        config (ToeholdValeriConfig): Model configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        ToeholdValeriOutput: Predicted normalized ON and OFF fluorescence per switch.

    Example:
        >>> result = run_toehold_valeri(example_input())
        >>> result.results[0].on
    """
    logger.debug("Using standalone venv for the Valeri toehold CNN")
    payload = ToolInstance.dispatch(
        "toehold",
        {"operation": "valeri", "sequences": inputs.switch_sequences, "device": "cpu"},
        instance=instance,
        config=config,
    )
    rows = payload["predictions"]
    if len(rows) != len(inputs.switch_sequences):
        raise ValueError(f"Expected {len(inputs.switch_sequences)} Valeri predictions, got {len(rows)}")
    return ToeholdValeriOutput(
        results=[
            ToeholdValeriResult(switch_sequence=sequence, on=float(on), off=float(off))
            for sequence, (on, off) in zip(inputs.switch_sequences, rows, strict=True)
        ],
        metadata={"num_sequences": len(rows)},
    )
