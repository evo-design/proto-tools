"""OSTIR prediction of bacterial translation initiation rates from mRNA sequence."""

import logging
import re
from pathlib import Path
from typing import Any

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

# 3' end of the E. coli 16S rRNA, OSTIR's default anti-Shine-Dalgarno sequence.
ECOLI_ANTI_SHINE_DALGARNO = "ACCTCCTTA"

_NUCLEOTIDES = re.compile(r"^[ACGTUacgtu]+$")


# ============================================================================
# Data Models
# ============================================================================
class OstirPrediction(BaseModel):
    """OSTIR free energies and predicted initiation rate for one start codon.

    Attributes:
        start_codon (str): Start codon evaluated (AUG, GUG or UUG).
        start_position (int): 1-indexed position of the first base of the start codon.
        expression (float): Predicted translation initiation rate (arbitrary units).
        rbs_distance_bp (int): Spacing in nt between the Shine-Dalgarno pairing and the start codon.
        dG_total (float): Total free energy of ribosome-mRNA assembly (kcal/mol).
        dG_rRNA_mRNA (float): Hybridization energy of the 16S rRNA tail to the mRNA (kcal/mol).
        dG_mRNA (float): Folding energy of the mRNA around the start codon (kcal/mol).
        dG_spacing (float): Penalty for non-optimal Shine-Dalgarno spacing (kcal/mol).
        dG_standby (float): Energy to unfold the ribosome standby site (kcal/mol).
        dG_start_codon (float): Start codon contribution (kcal/mol).
    """

    start_codon: str = Field(title="Start Codon", description="Start codon evaluated (AUG, GUG or UUG)")
    start_position: int = Field(
        title="Start Position", description="1-indexed position of the start codon's first base"
    )
    expression: float = Field(title="Expression", description="Predicted translation initiation rate (arbitrary units)")
    rbs_distance_bp: int = Field(
        title="RBS Distance", description="Spacing in nt between the Shine-Dalgarno pairing and the start codon"
    )
    dG_total: float = Field(title="dG Total", description="Total free energy of ribosome-mRNA assembly (kcal/mol)")
    dG_rRNA_mRNA: float = Field(title="dG rRNA:mRNA", description="16S rRNA tail hybridization energy (kcal/mol)")
    dG_mRNA: float = Field(title="dG mRNA", description="mRNA folding energy around the start codon (kcal/mol)")
    dG_spacing: float = Field(title="dG Spacing", description="Shine-Dalgarno spacing penalty (kcal/mol)")
    dG_standby: float = Field(title="dG Standby", description="Standby-site unfolding energy (kcal/mol)")
    dG_start_codon: float = Field(title="dG Start Codon", description="Start codon contribution (kcal/mol)")


class OstirSequenceResult(BaseModel):
    """OSTIR predictions for one input mRNA.

    Attributes:
        sequence_id (str): Positional ID of the input sequence (``seq_0``, ``seq_1``, ...).
        predictions (list[OstirPrediction]): One prediction per evaluated start codon, by position.
    """

    sequence_id: str = Field(title="Sequence ID", description="Positional ID of the input sequence")
    predictions: list[OstirPrediction] = Field(
        default_factory=list,
        title="Predictions",
        description="One prediction per evaluated start codon, sorted by position",
    )

    @property
    def max_expression(self) -> float | None:
        """Highest predicted initiation rate across the evaluated start codons, or None if there are none."""
        return max((p.expression for p in self.predictions), default=None)


# Input:
class OstirInput(BaseToolInput):
    """Input for OSTIR translation initiation rate prediction.

    Attributes:
        sequences (list[str]): mRNA sequences (DNA or RNA alphabet), each including the 5' UTR.
        start_positions (list[int | None] | None): Optional 1-indexed start codon position per
            sequence. ``None`` evaluates every AUG/GUG/UUG in the sequence.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="mRNA sequences (ACGT or ACGU) including the 5' UTR upstream of the start codon",
    )
    start_positions: list[int | None] | None = InputField(
        default=None,
        broadcastable=True,
        title="Start Positions",
        description="1-indexed start codon position per sequence; None evaluates every start codon",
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
        """Reject sequences OSTIR would silently skip (empty or non-nucleotide characters)."""
        for i, seq in enumerate(value):
            if not _NUCLEOTIDES.match(seq):
                raise ValueError(f"ostir: sequence {i} must be non-empty and contain only A, C, G, T or U.")
        return value

    @field_validator("start_positions", mode="before")
    @classmethod
    def normalize_start_positions(cls, value: Any) -> Any:
        """Convert a single start position to a one-element list."""
        if isinstance(value, int):
            return [value]
        return value

    @model_validator(mode="after")
    def validate_start_positions(self) -> "OstirInput":
        """Broadcast start positions, then keep each one inside its sequence."""
        broadcast: OstirInput = self.broadcast_parallel_fields("sequences")  # type: ignore[assignment]
        if broadcast.start_positions is not None:
            for i, (seq, pos) in enumerate(zip(broadcast.sequences, broadcast.start_positions, strict=True)):
                if pos is not None and not 1 <= pos <= len(seq):
                    raise ValueError(f"ostir: start position {pos} is outside sequence {i} (length {len(seq)}).")
        return broadcast


# Output:
class OstirOutput(BaseToolOutput):
    """Output from OSTIR translation initiation rate prediction.

    Attributes:
        results (list[OstirSequenceResult]): Per-sequence predictions, in input order.
    """

    results: list[OstirSequenceResult] = Field(
        default_factory=list,
        title="Results",
        description="Per-sequence start codon predictions, in input order",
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
        rows = [
            {"sequence_id": result.sequence_id, **prediction.model_dump()}
            for result in self.results
            for prediction in result.predictions
        ]
        df = pd.DataFrame(rows)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class OstirConfig(BaseConfig):
    """Configuration for OSTIR.

    Attributes:
        anti_shine_dalgarno (str): The 9 nt at the 3' end of the host 16S rRNA. Default E. coli.
        circular (bool): Treat each sequence as circular. Default False.
        threads (int): Worker processes OSTIR uses within one sequence. Default 1.
    """

    anti_shine_dalgarno: str = ConfigField(
        title="Anti-Shine-Dalgarno",
        default=ECOLI_ANTI_SHINE_DALGARNO,
        min_length=9,
        max_length=9,
        description="The 9 nt at the 3' end of the host 16S rRNA (DNA or RNA); default is E. coli",
    )
    circular: bool = ConfigField(
        title="Circular",
        default=False,
        description="Treat each sequence as circular so start codons near the ends see wraparound context",
    )
    threads: int = ConfigField(
        title="Threads",
        default=1,
        ge=1,
        include_in_key=False,
        description="Worker processes OSTIR uses within one sequence; does not change predictions",
    )

    @field_validator("anti_shine_dalgarno")
    @classmethod
    def validate_anti_shine_dalgarno(cls, value: str) -> str:
        """Require a nucleotide anti-Shine-Dalgarno, which OSTIR would otherwise skip silently."""
        if not _NUCLEOTIDES.match(value):
            raise ValueError("ostir: anti_shine_dalgarno must contain only A, C, G, T or U.")
        return value


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """OSTIR's README example: a short 5' UTR with a Shine-Dalgarno motif and an AUG start codon."""
    return OstirInput(sequences=["ACUUCUAAUUUAUUCUAUUUAUUCGCGGAUAUGCAUAGGAGUGCUUCGAUGUCAU"])


@tool(
    key="ostir",
    label="OSTIR Translation Initiation Rate",
    category="gene_annotation",
    input_class=OstirInput,
    config_class=OstirConfig,
    output_class=OstirOutput,
    description="Predict bacterial translation initiation rates and RBS free energies from mRNA sequence",
    example_input=example_input,
    iterable_input_fields=["sequences", "start_positions"],
    iterable_output_field="results",
    max_chunk_size=256,
    cacheable=True,
)
def run_ostir(
    inputs: OstirInput,
    config: OstirConfig,
    instance: Any = None,
) -> OstirOutput:
    """Predict translation initiation rates for the start codons of bacterial mRNAs.

    Runs OSTIR, the open-source successor of the Salis Lab RBS Calculator v1. For each start
    codon it computes the 16S rRNA:mRNA hybridization, mRNA folding, spacing, standby-site and
    start codon free energies with ViennaRNA and converts their sum into an initiation rate.

    Args:
        inputs (OstirInput): mRNA sequences and optional start codon positions.
        config (OstirConfig): Host anti-Shine-Dalgarno, topology and threading.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        OstirOutput: Per-sequence predictions, one per evaluated start codon.

    Examples:
        >>> seq = "ACUUCUAAUUUAUUCUAUUUAUUCGCGGAUAUGCAUAGGAGUGCUUCGAUGUCAU"
        >>> result = run_ostir(OstirInput(sequences=[seq]), OstirConfig())
        >>> print(result.results[0].max_expression)
    """
    start_positions = inputs.start_positions or [None] * len(inputs.sequences)
    input_data = {
        "sequences": inputs.sequences,
        "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
        "start_positions": start_positions,
        "config": {
            "anti_shine_dalgarno": config.anti_shine_dalgarno,
            "circular": config.circular,
            "threads": config.threads,
        },
        "device": "cpu",
    }

    logger.debug("Dispatching %d sequences to the ostir env", len(inputs.sequences))
    output_data = ToolInstance.dispatch("ostir", input_data, instance=instance, config=config)

    results = [
        OstirSequenceResult(
            sequence_id=result["sequence_id"],
            predictions=[OstirPrediction(**p) for p in result["predictions"]],
        )
        for result in output_data["results"]
    ]
    return OstirOutput(
        metadata={
            "anti_shine_dalgarno": config.anti_shine_dalgarno,
            "circular": config.circular,
            "num_sequences": len(inputs.sequences),
        },
        results=results,
    )
