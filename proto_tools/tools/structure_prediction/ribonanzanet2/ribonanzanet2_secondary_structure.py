"""Predict RNA secondary structure, including pseudoknots, with the RibonanzaNet2 pairing head."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from proto_tools.tools.structure_prediction.ribonanzanet2.ribonanzanet2_reactivity import (
    RibonanzaNet2ReactivityInput,
    local_checkpoint_reason,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolOutput, ConfigField, ToolInstance
from proto_tools.utils.device import RemoteDevice

logger = logging.getLogger(__name__)

# Staged checkpoint names; "alpha-ss" is the five-model rnet2-alpha-ss-weights ensemble (SETUP.md).
RIBONANZANET2_SS_CHECKPOINTS = ("alpha-ss",)


# ============================================================================
# Data Models
# ============================================================================
# Input:
class RibonanzaNet2SecondaryStructureInput(RibonanzaNet2ReactivityInput):
    """RNA sequences whose secondary structures to predict."""


# Config:
class RibonanzaNet2SecondaryStructureConfig(BaseConfig):
    """RibonanzaNet2 secondary-structure configuration.

    Attributes:
        device (str): Device used for inference.
        model_checkpoint (str): Staged ensemble name ('alpha-ss') or a path to one fine-tuned
            secondary-structure state dict.
        theta (float): Pair-probability threshold a Hungarian-assigned pair must exceed.
        min_len_helix (int): Shortest helix kept after decoding; shorter helices are removed.
        return_pair_probabilities (bool): Include the full L x L pair-probability matrix.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run RibonanzaNet2 inference on",
        include_in_key=False,
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="alpha-ss",
        description="Staged ensemble ('alpha-ss') or a path to one secondary-structure state dict",
        reload_on_change=True,
    )
    theta: float = ConfigField(
        title="Pair Threshold",
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum pair probability for a Hungarian-assigned pair (upstream default 0.5)",
    )
    min_len_helix: int = ConfigField(
        title="Minimum Helix Length",
        default=1,
        ge=1,
        description="Remove helices shorter than this many stacked pairs (upstream default 1)",
    )
    return_pair_probabilities: bool = ConfigField(
        title="Return Pair Probabilities",
        default=False,
        description="Include the L x L pair-probability matrix of the selected model",
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local checkpoint path isn't present on a hosted worker."""
        return local_checkpoint_reason(self.model_checkpoint, RIBONANZANET2_SS_CHECKPOINTS, device)


# Output:
class RibonanzaNet2SecondaryStructureResult(BaseModel):
    """Predicted secondary structure for one RNA.

    Attributes:
        sequence (str): The folded RNA sequence (uppercase, U for T).
        dot_bracket (str): Structure in dot-bracket notation; pseudoknots use [], {}, <>.
        base_pairs (list[tuple[int, int]]): Paired positions (i, j), 1-indexed with i < j.
        confidence (float | None): Mean pair probability over entries above 0.5.
        global_ef1 (float): Expected F1 of the structure under the predicted probabilities.
        crossed_pair_ef1 (float | None): Expected F1 restricted to crossed (pseudoknotted) pairs.
        selected_model (str): Ensemble member whose prediction was decoded.
        pair_probabilities (list[list[float]] | None): L x L pair probabilities, when requested.
    """

    sequence: str = Field(title="Sequence", description="Folded RNA sequence (uppercase, U for T)")
    dot_bracket: str = Field(
        title="Dot-Bracket", description="Structure in dot-bracket notation; pseudoknots use [], {} and <>"
    )
    base_pairs: list[tuple[int, int]] = Field(
        title="Base Pairs", description="Paired positions (i, j), 1-indexed with i < j"
    )
    confidence: float | None = Field(
        title="Confidence",
        description="Mean pair probability over entries above 0.5; None when no entry exceeds 0.5",
    )
    global_ef1: float = Field(
        title="Global eF1", description="Expected F1 of the decoded structure under the pair probabilities"
    )
    crossed_pair_ef1: float | None = Field(
        title="Crossed-Pair eF1",
        description="Expected F1 of the crossed (pseudoknotted) pairs; None when no pairs cross",
    )
    selected_model: str = Field(title="Selected Model", description="Ensemble member whose prediction was decoded")
    pair_probabilities: list[list[float]] | None = Field(
        default=None,
        title="Pair Probabilities",
        description="L x L pair-probability matrix of the selected model, when requested",
    )


class RibonanzaNet2SecondaryStructureOutput(BaseToolOutput):
    """Batch of RibonanzaNet2 secondary-structure predictions.

    Attributes:
        results (list[RibonanzaNet2SecondaryStructureResult]): One structure per input sequence, in input order.
        model_checkpoint (str): Checkpoint that produced the predictions.
    """

    results: list[RibonanzaNet2SecondaryStructureResult] = Field(
        title="Results", description="Per-sequence secondary structures, in input order"
    )
    model_checkpoint: str = Field(title="Model Checkpoint", description="Checkpoint that produced the predictions")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[RibonanzaNet2SecondaryStructureResult]:  # type: ignore[override]
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return supported export formats."""
        return ["json", "fasta"]

    @property
    def output_format_default(self) -> str:
        """Return the default export format."""
        return "fasta"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Export structures as JSON, or as a dot-bracket FASTA (header, sequence, structure)."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "fasta":
            lines = []
            for index, result in enumerate(self.results):
                lines += [f">sequence_{index} confidence={result.confidence}", result.sequence, result.dot_bracket]
            path.write_text("\n".join(lines) + "\n")
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> RibonanzaNet2SecondaryStructureInput:
    """Return the CASP15 target R1107 (human CPEB3 ribozyme), which carries a pseudoknot."""
    return RibonanzaNet2SecondaryStructureInput(
        sequences=["GGGGGCCACAGCAGAAGCGUUCACGUCGCAGCCCCUGUCAGCCAUUGCACUCCGGCUGCGAAUUCUGCU"]
    )


@tool(
    key="ribonanzanet2-secondary-structure",
    label="RibonanzaNet2 Secondary Structure",
    category="structure_prediction",
    input_class=RibonanzaNet2SecondaryStructureInput,
    config_class=RibonanzaNet2SecondaryStructureConfig,
    output_class=RibonanzaNet2SecondaryStructureOutput,
    description="Predict RNA secondary structure with pseudoknots from RibonanzaNet2 pair probabilities",
    uses_gpu=True,
    device_count="1",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=200,
    cacheable=True,
)
def run_ribonanzanet2_secondary_structure(
    inputs: RibonanzaNet2SecondaryStructureInput,
    config: RibonanzaNet2SecondaryStructureConfig,
    instance: Any = None,
) -> RibonanzaNet2SecondaryStructureOutput:
    """Predict secondary structures with the RibonanzaNet2 pairing head and Hungarian decoding.

    Args:
        inputs (RibonanzaNet2SecondaryStructureInput): RNA sequences to fold.
        config (RibonanzaNet2SecondaryStructureConfig): Checkpoint, decoding and device settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        RibonanzaNet2SecondaryStructureOutput: One structure per sequence, with its dot-bracket,
            1-indexed base pairs, confidence and expected F1.

    Example:
        >>> result = run_ribonanzanet2_secondary_structure(
        ...     RibonanzaNet2SecondaryStructureInput(sequences=["GGGACGCGCGAAAGCGCGUCCC"])
        ... )
        >>> len(result.results[0].dot_bracket)
        22
    """
    logger.debug("Using standalone venv for RibonanzaNet2 secondary-structure prediction")
    payload = ToolInstance.dispatch(
        "ribonanzanet2",
        {
            "operation": "predict_structure",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "theta": config.theta,
            "min_len_helix": config.min_len_helix,
            "return_pair_probabilities": config.return_pair_probabilities,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )
    structures = payload["structures"]
    if len(structures) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} RibonanzaNet2 structures, got {len(structures)}")
    results = []
    for sequence, structure in zip(inputs.sequences, structures, strict=True):
        if len(structure["dot_bracket"]) != len(sequence):
            raise ValueError(
                f"RibonanzaNet2 returned a structure whose length differs from its {len(sequence)}-nt input"
            )
        results.append(RibonanzaNet2SecondaryStructureResult(sequence=sequence, **structure))
    return RibonanzaNet2SecondaryStructureOutput(
        results=results,
        model_checkpoint=config.model_checkpoint,
        metadata={"num_sequences": len(results), "model_checkpoint": config.model_checkpoint},
    )
