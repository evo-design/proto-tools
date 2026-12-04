"""Saluki prediction of mRNA half-life from the mature transcript sequence and its annotation."""

import csv
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, field_validator, model_validator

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

# params.json of every Saluki train_gru model: 12,288 nt in, 6 tracks (ACGT, codon frame, splice).
SALUKI_SEQUENCE_LENGTH = 12288
# 10 cross-validation folds x 5 random initializations, as published (Zenodo 6326409).
SALUKI_FOLDS = [f"f{fold}_c{cycle}" for fold in range(10) for cycle in range(5)]

_RNA = re.compile(r"^[ACGTU]+$")
_FOLD = re.compile(r"^f\d_c[0-4]$")


# ============================================================================
# Data Models
# ============================================================================
class SalukiTranscript(BaseModel):
    """One mature mRNA and the annotation Saluki reads alongside the sequence.

    Attributes:
        sequence (str): Mature transcript, 5' to 3' (A/C/G/T; U is read as T).
        cds_start (int | None): 1-indexed first nucleotide of the start codon, or None for no CDS.
        cds_end (int | None): 1-indexed last nucleotide of the last sense codon (stop codon excluded,
            as in GENCODE CDS features), or None for no CDS.
        exon_ends (list[int]): 1-indexed last nucleotide of each exon, marked on the splice track.
    """

    sequence: str = Field(title="Sequence", description="Mature transcript 5'->3' (A/C/G/T; U read as T)")
    cds_start: int | None = Field(
        default=None, title="CDS Start", description="1-indexed first nt of the start codon; None if non-coding"
    )
    cds_end: int | None = Field(
        default=None, title="CDS End", description="1-indexed last nt of the last sense codon (stop excluded)"
    )
    exon_ends: list[int] = Field(
        default_factory=list,
        title="Exon Ends",
        description="1-indexed last nt of each exon (splice track); upstream also marks the final exon",
    )

    @field_validator("sequence")
    @classmethod
    def normalize_sequence(cls, value: str) -> str:
        """Uppercase, read U as T, and require A/C/G/T."""
        sequence = value.strip().upper().replace("U", "T")
        if not _RNA.match(sequence):
            raise ValueError("saluki-half-life: sequence must contain only A, C, G, T or U.")
        return sequence

    @model_validator(mode="after")
    def validate_annotation(self) -> "SalukiTranscript":
        """Require a whole-codon CDS inside the transcript and exon ends within it."""
        length = len(self.sequence)
        if (self.cds_start is None) != (self.cds_end is None):
            raise ValueError("saluki-half-life: give both cds_start and cds_end, or neither.")
        if self.cds_start is not None and self.cds_end is not None:
            if not 1 <= self.cds_start <= self.cds_end <= length:
                raise ValueError(f"saluki-half-life: CDS {self.cds_start}-{self.cds_end} must lie within 1-{length}.")
            if (self.cds_end - self.cds_start + 1) % 3:
                raise ValueError("saluki-half-life: the CDS length (cds_end - cds_start + 1) must be a multiple of 3.")
        if any(not 1 <= end <= length for end in self.exon_ends):
            raise ValueError(f"saluki-half-life: exon_ends must lie within 1-{length}.")
        self.exon_ends = sorted(set(self.exon_ends))
        return self


# Input:
class SalukiHalfLifeInput(BaseToolInput):
    """Input for Saluki half-life prediction.

    Attributes:
        transcripts (list[SalukiTranscript]): Mature mRNAs with their CDS and exon ends. A bare
            sequence string is read as a transcript with no CDS and no splice sites.
    """

    transcripts: list[SalukiTranscript] = InputField(
        title="Transcripts",
        description="Mature mRNAs with CDS and exon-end annotation; transcripts over 12,288 nt keep the 3' end",
        min_length=1,
    )

    @field_validator("transcripts", mode="before")
    @classmethod
    def normalize_transcripts(cls, value: Any) -> Any:
        """Accept a single transcript, and bare sequences as unannotated transcripts."""
        if isinstance(value, (str, dict, SalukiTranscript)):
            value = [value]
        if isinstance(value, list):
            return [{"sequence": item} if isinstance(item, str) else item for item in value]
        return value

    def __len__(self) -> int:
        return len(self.transcripts)


class SalukiPrediction(BaseModel):
    """Saluki prediction for one transcript.

    Attributes:
        half_life (float): Mean prediction over the selected models, in the training target's units
            (standardized log half-life; higher is more stable).
        model_predictions (list[float]): One prediction per selected model, in ``metadata["models"]`` order.
    """

    half_life: float = Field(
        title="Half-Life", description="Mean predicted standardized log half-life; higher is more stable"
    )
    model_predictions: list[float] = Field(
        title="Model Predictions", description="Per-model predictions, in metadata['models'] order"
    )


# Output:
class SalukiHalfLifeOutput(BaseToolOutput):
    """Output from Saluki half-life prediction.

    Attributes:
        results (list[SalukiPrediction]): Per-transcript predictions, in input order.
    """

    results: list[SalukiPrediction] = Field(
        default_factory=list, title="Results", description="Per-transcript predictions, in input order"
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
        """Export one row per transcript (CSV) or the full model (JSON)."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
        elif file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["transcript_index", "half_life"])
                for index, result in enumerate(self.results):
                    writer.writerow([index, result.half_life])
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class SalukiHalfLifeConfig(BaseConfig):
    """Configuration for Saluki half-life prediction.

    Attributes:
        model_checkpoint (str): ``ensemble`` (mean of all 50 published models) or one model,
            ``f{fold}_c{cycle}`` with fold 0-9 and cycle 0-4.
        species (Literal["human", "mouse"]): Which head's checkpoint to use: human or mouse half-lives.
    """

    model_checkpoint: str = ConfigField(
        title="Model",
        default="ensemble",
        reload_on_change=True,
        description="'ensemble' (mean of all 50 models) or one model 'f{fold}_c{cycle}', e.g. 'f0_c0'",
    )
    species: Literal["human", "mouse"] = ConfigField(
        title="Species",
        default="human",
        reload_on_change=True,
        description="Head trained on human ('human') or mouse ('mouse') mRNA half-lives",
    )

    @field_validator("model_checkpoint")
    @classmethod
    def validate_checkpoint(cls, value: str) -> str:
        """Accept 'ensemble' or a published fold/cycle name."""
        if value != "ensemble" and not _FOLD.match(value):
            raise ValueError("saluki-half-life: model_checkpoint must be 'ensemble' or 'f{0-9}_c{0-4}', e.g. 'f0_c0'.")
        return value

    @classmethod
    def minimal(cls, **kwargs: Any) -> "SalukiHalfLifeConfig":
        """One model instead of the 50-model ensemble, so smoke and device tests load in seconds."""
        kwargs.setdefault("model_checkpoint", "f0_c0")
        return cast("SalukiHalfLifeConfig", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> SalukiHalfLifeInput:
    """A synthetic three-exon mRNA: 5' UTR, a 300-nt CDS, and a 3' UTR with two AU-rich elements."""
    utr5 = "GCCGCCACCGGAGCTTCGGACTCCAGCGAGCAGAAG"
    cds = "ATG" + "GCTGAAGACCTGCGCAAGTTCGTGGAGAACATCAGCCAGGTG" * 7 + "GCC"
    utr3 = (
        "TAA"
        + "GGCTGGAGCCTCGGTGGCCATGCTTCTTGCCCCTTGGG"
        + "ATTTA" * 6
        + "CTTCCTGCACCCGTACCCCCGTGGTCTTTGAATAAAGTCTGAGTGGGC"
    )
    sequence = utr5 + cds + utr3
    cds_start, cds_end = len(utr5) + 1, len(utr5) + len(cds)
    return SalukiHalfLifeInput(
        transcripts=[
            SalukiTranscript(
                sequence=sequence, cds_start=cds_start, cds_end=cds_end, exon_ends=[120, 260, len(sequence)]
            )
        ]
    )


@tool(
    key="saluki-half-life",
    label="Saluki mRNA Half-Life",
    category="sequence_scoring",
    input_class=SalukiHalfLifeInput,
    config_class=SalukiHalfLifeConfig,
    output_class=SalukiHalfLifeOutput,
    description="Predict human or mouse mRNA half-life from the mature transcript, CDS and splice sites with Saluki",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["transcripts"],
    iterable_output_field="results",
    max_chunk_size=256,
    cacheable=True,
)
def run_saluki_half_life(
    inputs: SalukiHalfLifeInput,
    config: SalukiHalfLifeConfig,
    instance: Any = None,
) -> SalukiHalfLifeOutput:
    """Predict mRNA half-lives with Saluki (Agarwal & Kelley, 2022).

    Saluki is a convolutional and recurrent network that reads a mature mRNA as six tracks (one-hot
    nucleotides, a codon-frame track marking the first nucleotide of each codon, and a splice track
    marking each exon end) and predicts its standardized log half-life.

    Args:
        inputs (SalukiHalfLifeInput): Transcripts with their CDS and exon ends.
        config (SalukiHalfLifeConfig): Model (one fold or the 50-model ensemble) and species head.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        SalukiHalfLifeOutput: Per-transcript mean and per-model predictions.

    Examples:
        >>> result = run_saluki_half_life(example_input(), SalukiHalfLifeConfig(species="human"))
        >>> result.results[0].half_life
    """
    models = SALUKI_FOLDS if config.model_checkpoint == "ensemble" else [config.model_checkpoint]
    input_data = {
        "transcripts": [t.model_dump() for t in inputs.transcripts],
        "models": models,
        "species": config.species,
        "device": "cpu",
    }
    logger.debug("Dispatching %d transcripts to the saluki env", len(inputs.transcripts))
    output_data = ToolInstance.dispatch("saluki", input_data, instance=instance, config=config)
    predictions = output_data["predictions"]
    if len(predictions) != len(inputs.transcripts):
        raise ValueError(f"Expected {len(inputs.transcripts)} Saluki predictions, got {len(predictions)}")
    results = [
        SalukiPrediction(half_life=sum(per_model) / len(per_model), model_predictions=per_model)
        for per_model in predictions
    ]
    return SalukiHalfLifeOutput(
        metadata={"model_checkpoint": config.model_checkpoint, "species": config.species, "models": models},
        results=results,
    )
