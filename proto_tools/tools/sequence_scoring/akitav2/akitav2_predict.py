"""AkitaV2 prediction of Hi-C / Micro-C contact maps from 1.3 Mb of DNA sequence."""

import logging
import re
from pathlib import Path
from typing import Any, Literal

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

# params.json of every AkitaV2 fold: 1,310,720 bp in, 2,048 bp bins, 64 bins cropped per side,
# upper triangle above diagonal offset 2 of the 512 x 512 map.
AKITAV2_SEQUENCE_LENGTH = 1_310_720
AKITAV2_BIN_SIZE = 2048
AKITAV2_MAP_SIZE = 512
AKITAV2_DIAGONAL_OFFSET = 2
AKITAV2_CROP_BP = 64 * AKITAV2_BIN_SIZE

# hg38_targets.txt identifiers, in head output order.
HUMAN_TARGETS = ["HFF", "H1hESC", "GM12878", "IMR90", "HCT116"]
# mm10_targets.txt identifiers, in head output order.
MOUSE_TARGETS = [
    "Hsieh2019_mESC_uC",
    "Bonev2017_mESC",
    "Bonev2017_CN",
    "Bonev2017_ncx_CN",
    "Bonev2017_NPC",
    "Bonev2017_ncx_NPC",
]

_DNA = re.compile(r"^[ACGTNacgtn]+$")


# ============================================================================
# Data Models
# ============================================================================
class AkitaV2Prediction(BaseModel):
    """AkitaV2 contact-map prediction for one input sequence.

    Attributes:
        sequence_id (str): Positional ID of the input sequence (``seq_0``, ``seq_1``, ...).
        targets (list[str]): Cell-type identifiers, one per predicted map.
        upper_tri (list[list[float]]): Per target, the upper triangle (diagonal offset 2) of the
            512 x 512 log(observed/expected) contact map, in ``numpy.triu_indices`` order.
    """

    sequence_id: str = Field(title="Sequence ID", description="Positional ID of the input sequence")
    targets: list[str] = Field(title="Targets", description="Cell-type identifiers, one per predicted map")
    upper_tri: list[list[float]] = Field(
        title="Upper Triangle",
        description="Per target, upper triangle (offset 2) of the 512 x 512 log(obs/exp) map",
    )

    def to_matrix(self, target: str | int = 0) -> Any:
        """Return one target's symmetric 512 x 512 map (numpy), NaN within the diagonal offset.

        Args:
            target (str | int): Target identifier or index into ``targets``.

        Returns:
            Any: The dense contact map, a float32 ``numpy.ndarray``.
        """
        import numpy as np

        index = self.targets.index(target) if isinstance(target, str) else target
        matrix = np.full((AKITAV2_MAP_SIZE, AKITAV2_MAP_SIZE), np.nan, dtype="float32")
        rows, cols = np.triu_indices(AKITAV2_MAP_SIZE, AKITAV2_DIAGONAL_OFFSET)
        matrix[rows, cols] = self.upper_tri[index]
        matrix[cols, rows] = self.upper_tri[index]
        return matrix


# Input:
class AkitaV2PredictInput(BaseToolInput):
    """Input for AkitaV2 contact-map prediction.

    Attributes:
        sequences (list[str]): DNA sequences of exactly 1,310,720 bp (ACGT; N is all-zero).
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="DNA sequences of exactly 1,310,720 bp (ACGT; N is encoded as all zeros)",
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
        """Require the model's fixed input length and a DNA alphabet."""
        for i, seq in enumerate(value):
            if len(seq) != AKITAV2_SEQUENCE_LENGTH:
                raise ValueError(
                    f"akitav2-predict: sequence {i} is {len(seq)} bp; AkitaV2 takes exactly {AKITAV2_SEQUENCE_LENGTH} bp."
                )
            if not _DNA.match(seq):
                raise ValueError(f"akitav2-predict: sequence {i} must contain only A, C, G, T or N.")
        return [seq.upper() for seq in value]


# Output:
class AkitaV2PredictOutput(BaseToolOutput):
    """Output from AkitaV2 contact-map prediction.

    Attributes:
        results (list[AkitaV2Prediction]): Per-sequence predictions, in input order.
    """

    results: list[AkitaV2Prediction] = Field(
        default_factory=list,
        title="Results",
        description="Per-sequence contact-map predictions, in input order",
    )

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["npz", "json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "npz"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        import json

        import numpy as np

        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "npz":
            payload: dict[str, Any] = {r.sequence_id: np.asarray(r.upper_tri, dtype="float32") for r in self.results}
            payload["targets"] = np.asarray(self.results[0].targets if self.results else [])
            np.savez_compressed(path, **payload)
        elif file_format == "json":
            path.write_text(json.dumps([r.model_dump() for r in self.results]))
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class AkitaV2PredictConfig(BaseConfig):
    """Configuration for AkitaV2 contact-map prediction.

    Attributes:
        model_checkpoint (Literal["f0c0", "f1c0", "f2c0", "f3c0", "f4c0", "f5c0", "f6c0", "f7c0"]):
            Cross-validation fold model. Default ``f0c0``.
        species (Literal["human", "mouse"]): Output head: 5 human (hg38) or 6 mouse (mm10) maps.
        ensemble_rc (bool): Average with the reverse-complement prediction. Default False.
        ensemble_shifts (list[int]): Input shifts in bp to average over. Default ``[0]``.
    """

    model_checkpoint: Literal["f0c0", "f1c0", "f2c0", "f3c0", "f4c0", "f5c0", "f6c0", "f7c0"] = ConfigField(
        title="Model",
        default="f0c0",
        reload_on_change=True,
        description="Cross-validation fold model (f0c0 to f7c0); each was trained with a different held-out fold",
    )
    species: Literal["human", "mouse"] = ConfigField(
        title="Species",
        default="human",
        reload_on_change=True,
        description="Output head: 'human' (5 hg38 cell types) or 'mouse' (6 mm10 cell types)",
    )
    ensemble_rc: bool = ConfigField(
        title="Reverse-Complement Ensemble",
        default=False,
        description="Average with the prediction for the reverse complement (2x compute)",
    )
    ensemble_shifts: list[int] = ConfigField(
        title="Shift Ensemble",
        default_factory=lambda: [0],
        description="Input shifts in bp to average over, e.g. [-1, 0, 1]; [0] means no shifting",
    )

    @field_validator("ensemble_shifts")
    @classmethod
    def validate_shifts(cls, value: list[int]) -> list[int]:
        """Require at least one shift, each small relative to the 2,048 bp bin."""
        if not value or any(abs(s) >= AKITAV2_BIN_SIZE for s in value):
            raise ValueError("akitav2-predict: ensemble_shifts needs 1+ shifts, each with |shift| < 2048 bp.")
        return value


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """A reproducible random 1,310,720 bp sequence (real use: a genomic window, e.g. from a FASTA)."""
    import random

    rng = random.Random(0)  # noqa: S311 - reproducible example sequence, not cryptographic
    return AkitaV2PredictInput(sequences=["".join(rng.choices("ACGT", k=AKITAV2_SEQUENCE_LENGTH))])


@tool(
    key="akitav2-predict",
    label="AkitaV2 Contact Map Prediction",
    category="sequence_scoring",
    input_class=AkitaV2PredictInput,
    config_class=AkitaV2PredictConfig,
    output_class=AkitaV2PredictOutput,
    description="Predict human or mouse Hi-C/Micro-C contact maps (2,048 bp bins) from 1.3 Mb DNA with AkitaV2",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=4,
    cacheable=True,
)
def run_akitav2_predict(
    inputs: AkitaV2PredictInput,
    config: AkitaV2PredictConfig,
    instance: Any = None,
) -> AkitaV2PredictOutput:
    """Predict 3D genome contact maps from DNA sequence with AkitaV2.

    AkitaV2 (Smaruj et al., 2025) is a convolutional network trained jointly on human and mouse
    Hi-C and Micro-C. It reads 1,310,720 bp of sequence and predicts, per cell type, the
    log(observed/expected) contact map of the central 1,048,576 bp at 2,048 bp resolution.

    Args:
        inputs (AkitaV2PredictInput): Sequences of exactly 1,310,720 bp.
        config (AkitaV2PredictConfig): Fold model, species head, and augmentation ensemble.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        AkitaV2PredictOutput: Per-sequence upper-triangle contact maps for every target.

    Examples:
        >>> result = run_akitav2_predict(example_input(), AkitaV2PredictConfig(species="human"))
        >>> matrix = result.results[0].to_matrix("HFF")
    """
    input_data = {
        "sequences": inputs.sequences,
        "model_checkpoint": config.model_checkpoint,
        "species": config.species,
        "ensemble_rc": config.ensemble_rc,
        "ensemble_shifts": config.ensemble_shifts,
        "device": "cpu",
    }
    logger.debug("Dispatching %d sequences to the akitav2 env", len(inputs.sequences))
    output_data = ToolInstance.dispatch("akitav2", input_data, instance=instance, config=config)

    targets = HUMAN_TARGETS if config.species == "human" else MOUSE_TARGETS
    results = [
        AkitaV2Prediction(sequence_id=f"seq_{i}", targets=targets, upper_tri=maps)
        for i, maps in enumerate(output_data["upper_tri"])
    ]
    return AkitaV2PredictOutput(
        metadata={
            "model_checkpoint": config.model_checkpoint,
            "species": config.species,
            "bin_size": AKITAV2_BIN_SIZE,
            "map_size": AKITAV2_MAP_SIZE,
            "diagonal_offset": AKITAV2_DIAGONAL_OFFSET,
            "map_start_offset_bp": AKITAV2_CROP_BP,
        },
        results=results,
    )
