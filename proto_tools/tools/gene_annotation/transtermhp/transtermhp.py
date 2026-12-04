"""TransTermHP prediction of rho-independent (intrinsic) transcription terminators."""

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

_DNA = re.compile(r"^[ACGTacgt]+$")

# TransTermHP exits unless every sequence is longer than its maximum hairpin length (59) + 15.
MIN_SEQUENCE_LENGTH = 75


# ============================================================================
# Data Models
# ============================================================================
class TransTermHPTerminator(BaseModel):
    """One intrinsic terminator called by TransTermHP.

    Attributes:
        start (int): 1-indexed first base of the terminator on the input sequence.
        end (int): 1-indexed last base, inclusive. ``start <= end`` on both strands.
        strand (Literal["+", "-"]): Strand the terminator acts on.
        confidence (int): TransTermHP confidence, 0 to 100; higher is more likely a terminator.
        hairpin_score (float): Hairpin score (lower is a stronger hairpin).
        tail_score (float): U-tail score (lower is a more U-rich tail).
        left_flank (str): Up to 15 nt left of the hairpin, on the input (+) strand.
        left_stem (str): Left arm of the hairpin stem ('-' marks a gap).
        loop (str): Hairpin loop.
        right_stem (str): Right arm of the hairpin stem ('-' marks a gap).
        right_flank (str): Up to 15 nt right of the hairpin. The U-tract is here for '+'
            terminators and is the reverse complement of ``left_flank`` for '-' terminators.
        notes (str): TransTermHP notes for the call (e.g. ``gap 1``, ``bidir``).
    """

    start: int = Field(title="Start", description="1-indexed first base of the terminator on the input sequence")
    end: int = Field(title="End", description="1-indexed last base of the terminator, inclusive")
    strand: Literal["+", "-"] = Field(title="Strand", description="Strand the terminator acts on")
    confidence: int = Field(title="Confidence", description="TransTermHP confidence from 0 to 100; higher is better")
    hairpin_score: float = Field(title="Hairpin Score", description="Hairpin score; lower is a stronger hairpin")
    tail_score: float = Field(title="Tail Score", description="U-tail score; lower is a more U-rich tail")
    left_flank: str = Field(title="Left Flank", description="Up to 15 nt left of the hairpin, on the input (+) strand")
    left_stem: str = Field(title="Left Stem", description="Left arm of the hairpin stem, + strand ('-' marks a gap)")
    loop: str = Field(title="Loop", description="Hairpin loop sequence, + strand")
    right_stem: str = Field(title="Right Stem", description="Right arm of the hairpin stem, + strand ('-' marks a gap)")
    right_flank: str = Field(
        title="Right Flank", description="Up to 15 nt right of the hairpin, on the input (+) strand"
    )
    notes: str = Field(default="", title="Notes", description="TransTermHP notes for the call, e.g. 'gap 1'")


class TransTermHPSequenceResult(BaseModel):
    """TransTermHP calls for one input sequence.

    Attributes:
        sequence_id (str): Positional ID of the input sequence (``seq_0``, ``seq_1``, ...).
        terminators (list[TransTermHPTerminator]): Terminators at or above ``min_confidence``.
    """

    sequence_id: str = Field(title="Sequence ID", description="Positional ID of the input sequence")
    terminators: list[TransTermHPTerminator] = Field(
        default_factory=list,
        title="Terminators",
        description="Terminators at or above min_confidence, on both strands",
    )

    @property
    def max_confidence(self) -> int | None:
        """Highest confidence among the called terminators, or None if there are none."""
        return max((t.confidence for t in self.terminators), default=None)


# Input:
class TransTermHPInput(BaseToolInput):
    """Input for TransTermHP terminator prediction.

    Attributes:
        sequences (list[str]): DNA sequences to scan on both strands, each at least 75 nt.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="DNA sequences (ACGT, at least 75 nt) to scan for intrinsic terminators on both strands",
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
        """Require ACGT sequences longer than TransTermHP's minimum (max hairpin length + 15 = 74 nt)."""
        for i, seq in enumerate(value):
            if not _DNA.match(seq):
                raise ValueError(f"transtermhp: sequence {i} must contain only A, C, G and T.")
            if len(seq) < MIN_SEQUENCE_LENGTH:
                raise ValueError(
                    f"transtermhp: sequence {i} is {len(seq)} nt; TransTermHP needs at least {MIN_SEQUENCE_LENGTH}. "
                    "Pad short terminators with their flanking context."
                )
        return value


# Output:
class TransTermHPOutput(BaseToolOutput):
    """Output from TransTermHP terminator prediction.

    Attributes:
        results (list[TransTermHPSequenceResult]): Per-sequence terminator calls, in input order.
    """

    results: list[TransTermHPSequenceResult] = Field(
        default_factory=list,
        title="Results",
        description="Per-sequence terminator calls, in input order",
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
        rows = [{"sequence_id": r.sequence_id, **t.model_dump()} for r in self.results for t in r.terminators]
        df = pd.DataFrame(rows)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class TransTermHPConfig(BaseConfig):
    """Configuration for TransTermHP.

    Attributes:
        min_confidence (int): Report terminators with confidence at least this value. Default 76.
    """

    min_confidence: int = ConfigField(
        title="Minimum Confidence",
        default=76,
        ge=0,
        le=100,
        description="Report terminators with confidence >= this (TransTermHP --min-conf; default 76)",
    )


# ============================================================================
# Tool Implementation
# ============================================================================
# Phage lambda tR2 terminator region: a GC-rich hairpin followed by eight T's.
_LAMBDA_TR2 = "AATTCAGGGAACCTGCGCTTGGAGAAATAGCCCGCCTAATGAGCGGGCTTTTTTTTGAACAAAAGAATTC"


def example_input() -> Any:
    """The phage lambda tR2 terminator region between two 27 nt lacZ-derived flanks."""
    flank = "ATGACCATGATTACGGATTCACTGGCC"
    return TransTermHPInput(sequences=[flank + _LAMBDA_TR2 + flank])


@tool(
    key="transtermhp",
    label="TransTermHP Terminator Prediction",
    category="gene_annotation",
    input_class=TransTermHPInput,
    config_class=TransTermHPConfig,
    output_class=TransTermHPOutput,
    description="Predict rho-independent transcription terminators (hairpin + U-tail) with confidence scores",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=256,
    cacheable=True,
)
def run_transtermhp(
    inputs: TransTermHPInput,
    config: TransTermHPConfig,
    instance: Any = None,
) -> TransTermHPOutput:
    """Predict intrinsic transcription terminators on both strands of DNA sequences.

    Runs TransTermHP 2.09 with its random-sequence background (``expterm.dat``). Each sequence is
    framed by two 2 nt pseudo-genes in tail-to-tail orientation, the upstream recipe for running
    TransTermHP without a genome annotation, so terminators on either strand are reported.

    Args:
        inputs (TransTermHPInput): DNA sequences to scan.
        config (TransTermHPConfig): Confidence threshold.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        TransTermHPOutput: Per-sequence terminator calls.

    Examples:
        >>> flank = "ATGACCATGATTACGGATTCACTGGCC"
        >>> seq = flank + "AATTCAGGGAACCTGCGCTTGGAGAAATAGCCCGCCTAATGAGCGGGCTTTTTTTTGAACAAAAGAATTC" + flank
        >>> result = run_transtermhp(TransTermHPInput(sequences=[seq]), TransTermHPConfig())
        >>> print(result.results[0].max_confidence)
    """
    input_data = {
        "sequences": [s.upper() for s in inputs.sequences],
        "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
        "config": {"min_confidence": config.min_confidence},
        "device": "cpu",
    }
    logger.debug("Dispatching %d sequences to the transtermhp env", len(inputs.sequences))
    output_data = ToolInstance.dispatch("transtermhp", input_data, instance=instance, config=config)

    results = [
        TransTermHPSequenceResult(
            sequence_id=r["sequence_id"],
            terminators=[TransTermHPTerminator(**t) for t in r["terminators"]],
        )
        for r in output_data["results"]
    ]
    return TransTermHPOutput(
        metadata={"min_confidence": config.min_confidence, "num_sequences": len(inputs.sequences)},
        results=results,
    )
