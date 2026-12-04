"""Predict per-nucleotide 2A3 and DMS chemical reactivity of RNA with RibonanzaNet."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.device import RemoteDevice

logger = logging.getLogger(__name__)

# Bundled checkpoint names; standalone/setup.sh downloads each one.
RIBONANZANET_BUNDLED_CHECKPOINTS = ("ribonanzanet",)
_RNA_ALPHABET = frozenset("ACGU")


# ============================================================================
# Data Models
# ============================================================================
# Input:
class RibonanzaNetReactivityInput(BaseToolInput):
    """RNA sequences whose chemical-mapping profiles to predict.

    Attributes:
        sequences (list[str]): RNA sequences over A/C/G/U (any case). T is read
            as U, so DNA spellings of an RNA are accepted.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="RNA sequences (A/C/G/U, any case; T is read as U)",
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
        """Uppercase, convert T to U, and reject empty or non-ACGU sequences."""
        normalized = []
        for index, sequence in enumerate(sequences):
            rna = sequence.strip().upper().replace("T", "U")
            if not rna:
                raise ValueError(f"sequences[{index}] is empty")
            invalid = sorted(set(rna) - _RNA_ALPHABET)
            if invalid:
                raise ValueError(f"sequences[{index}] contains characters outside A/C/G/U/T: {invalid}")
            normalized.append(rna)
        return normalized

    def __len__(self) -> int:
        return len(self.sequences)


# Config:
class RibonanzaNetReactivityConfig(BaseConfig):
    """RibonanzaNet reactivity configuration.

    Attributes:
        device (str): Device used for inference.
        model_checkpoint (str): Bundled model name ('ribonanzanet') or a path to a
            RibonanzaNet state-dict checkpoint with the published architecture.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run RibonanzaNet inference on",
        include_in_key=False,
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="ribonanzanet",
        description="Bundled model name ('ribonanzanet') or a path to a RibonanzaNet .pt state dict",
        reload_on_change=True,
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local checkpoint path isn't present on a hosted worker."""
        if self.model_checkpoint not in RIBONANZANET_BUNDLED_CHECKPOINTS:
            return (
                f"model_checkpoint={self.model_checkpoint!r} is a local path not available on device='{device}'. "
                "Use the bundled 'ribonanzanet' checkpoint, or run locally."
            )
        return None


# Output:
class RibonanzaNetReactivityResult(BaseModel):
    """Predicted chemical-mapping profile for one RNA.

    Attributes:
        sequence (str): The scored RNA sequence (uppercase, U for T).
        reactivity_2a3 (list[float]): Predicted 2A3 (SHAPE) reactivity, one value per nucleotide.
        reactivity_dms (list[float]): Predicted DMS reactivity, one value per nucleotide.
    """

    sequence: str = Field(title="Sequence", description="Scored RNA sequence (uppercase, U for T)")
    reactivity_2a3: list[float] = Field(
        title="2A3 Reactivity",
        description="Predicted 2A3 (SHAPE) reactivity per nucleotide, 5' to 3'; higher means more flexible",
    )
    reactivity_dms: list[float] = Field(
        title="DMS Reactivity",
        description="Predicted DMS reactivity per nucleotide, 5' to 3'; informative mainly at A and C",
    )


class RibonanzaNetReactivityOutput(BaseToolOutput):
    """Batch of RibonanzaNet chemical-mapping predictions.

    Attributes:
        results (list[RibonanzaNetReactivityResult]): One profile per input sequence, in input order.
        model_checkpoint (str): Checkpoint that produced the predictions.
    """

    results: list[RibonanzaNetReactivityResult] = Field(
        title="Results", description="Per-sequence reactivity profiles, in input order"
    )
    model_checkpoint: str = Field(title="Model Checkpoint", description="Checkpoint that produced the predictions")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[RibonanzaNetReactivityResult]:  # type: ignore[override]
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
        """Export profiles as JSON, or as a long CSV with one row per nucleotide."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence_index", "position", "nucleotide", "reactivity_2a3", "reactivity_dms"])
                for index, result in enumerate(self.results):
                    for position, (nucleotide, value_2a3, value_dms) in enumerate(
                        zip(result.sequence, result.reactivity_2a3, result.reactivity_dms, strict=True), start=1
                    ):
                        writer.writerow([index, position, nucleotide, value_2a3, value_dms])
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> RibonanzaNetReactivityInput:
    """Return the c-di-GMP-II riboswitch aptamer crystallized in PDB 3Q3Z."""
    return RibonanzaNetReactivityInput(
        sequences=["GCGCGGAAACAAUGAUGAAUGGGUUUAAAUUGGGCACUUGACUCAUUUUGAGUUAGUAGUGCAACCGACCGUGCU"]
    )


@tool(
    key="ribonanzanet-reactivity",
    label="RibonanzaNet Chemical Reactivity",
    category="structure_prediction",
    input_class=RibonanzaNetReactivityInput,
    config_class=RibonanzaNetReactivityConfig,
    output_class=RibonanzaNetReactivityOutput,
    description="Predict per-nucleotide 2A3 (SHAPE) and DMS reactivity profiles of RNA with RibonanzaNet",
    uses_gpu=True,
    device_count="1",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=1000,
    cacheable=True,
)
def run_ribonanzanet_reactivity(
    inputs: RibonanzaNetReactivityInput,
    config: RibonanzaNetReactivityConfig,
    instance: Any = None,
) -> RibonanzaNetReactivityOutput:
    """Predict 2A3 and DMS chemical-mapping profiles with RibonanzaNet.

    Args:
        inputs (RibonanzaNetReactivityInput): RNA sequences to profile.
        config (RibonanzaNetReactivityConfig): Checkpoint and device settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        RibonanzaNetReactivityOutput: One profile per sequence, each with a 2A3 and a
            DMS value for every nucleotide.

    Example:
        >>> result = run_ribonanzanet_reactivity(RibonanzaNetReactivityInput(sequences=["GGGAAACCC"]))
        >>> len(result.results[0].reactivity_2a3)
        9
    """
    logger.debug("Using standalone venv for RibonanzaNet reactivity prediction")
    payload = ToolInstance.dispatch(
        "ribonanzanet",
        {
            "operation": "predict_reactivity",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )
    profiles = payload["profiles"]
    if len(profiles) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} RibonanzaNet profiles, got {len(profiles)}")
    results = []
    for sequence, profile in zip(inputs.sequences, profiles, strict=True):
        if len(profile["reactivity_2a3"]) != len(sequence) or len(profile["reactivity_dms"]) != len(sequence):
            raise ValueError(f"RibonanzaNet returned a profile whose length differs from its {len(sequence)}-nt input")
        results.append(
            RibonanzaNetReactivityResult(
                sequence=sequence,
                reactivity_2a3=profile["reactivity_2a3"],
                reactivity_dms=profile["reactivity_dms"],
            )
        )
    return RibonanzaNetReactivityOutput(
        results=results,
        model_checkpoint=config.model_checkpoint,
        metadata={"num_sequences": len(results), "model_checkpoint": config.model_checkpoint},
    )
