"""Predict polyadenylation cleavage at nucleotide resolution with APARENT2 (Linder et al., 2022)."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

APARENT2_WINDOW = 205
Aparent2Checkpoint = Literal["aparent2"]
# Library bias inputs, in upstream order (aparent/data/aparent_data_plasmid_v2.py). The upstream
# genome-wide analyses score native sequences with 'array', the designed-MPRA library.
Aparent2Library = Literal[
    "tomm5_up_n20c20_dn_c20",
    "tomm5_up_c20n20_dn_c20",
    "tomm5_up_n20c20_dn_n20",
    "tomm5_up_c20n20_dn_n20",
    "doubledope",
    "simple",
    "atr",
    "hsp",
    "snh",
    "sox",
    "wha",
    "array",
    "aar",
]
Aparent2Padding = Literal["construct", "zeros"]
# Reporter sequence immediately 3' of the variable region in the designed-MPRA ('array') plasmid
# (johli/aparent data/designed_mpra/unprocessed_data/v2_apa_array.gb, bases 1883-2086). Its BGH
# poly(A) signal (AATAAA at flank offset 123) is inside the window only for sequences ending before position 78.
ARRAY_CONSTRUCT_DOWNSTREAM = (
    "GGAGCAGATACTGGCTTAACTATGCGCCTCGACTGTGCCTTCTAGTTGCCAGCCATCTGTTGTTTGCCCCTCCCCCGTGCCTTCCTTGACCCTGGAAGGTGCCA"
    "CTCCCACTGTCCTTTCCTAATAAAATGAGGAAATTGCATCGCATTGTCTGAGTAGGTGTCATTCTATTCTGGGGGGTGGGGTGGGGCAGGACAGCAAGGG"
)


# ============================================================================
# Data Models
# ============================================================================
# Input:
class Aparent2CleavageInput(BaseToolInput):
    """Sequences to score, written 5' to 3' in RNA sense.

    Attributes:
        sequences (list[str]): Pre-mRNA 3'-end sequences of 1 to 205 nt over A/C/G/T/N (U is read as T).
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="3'-end sequences, 5' to 3' in RNA sense, 1-205 nt (A/C/G/T/N; U read as T)",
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
        """Uppercase, convert U to T, and reject empty sequences or characters outside A/C/G/T/N."""
        normalized = []
        for index, sequence in enumerate(sequences):
            seq = sequence.strip().upper().replace("U", "T")
            if not 1 <= len(seq) <= APARENT2_WINDOW:
                raise ValueError(f"sequences[{index}] is {len(seq)} nt; APARENT2 reads 1-{APARENT2_WINDOW} nt")
            invalid = sorted(set(seq) - set("ACGTN"))
            if invalid:
                raise ValueError(f"sequences[{index}] contains characters outside A/C/G/T/U/N: {invalid}")
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        return len(self.sequences)


# Config:
class Aparent2CleavageConfig(BaseConfig):
    """APARENT2 configuration.

    Attributes:
        model_checkpoint (Aparent2Checkpoint): Bundled model; 'aparent2' is the published ResNet
            trained on all MPRA libraries except the ClinVar wild-type set.
        window_start (int): 1-based position of each sequence's first nucleotide in the 205-nt window.
        padding (Aparent2Padding): What fills window positions 3' of a shorter sequence: 'construct'
            (the designed-MPRA reporter sequence) or 'zeros' (all-zero rows, upstream's 'X' padding).
            Positions 5' of the sequence are always zero.
        library (Aparent2Library): MPRA library bias; 'array' is what upstream uses for native sequences.
    """

    model_checkpoint: Aparent2Checkpoint = ConfigField(
        title="Model / Checkpoint",
        default="aparent2",
        description="Bundled model: 'aparent2' (ResNet trained on all libraries except ClinVar wild types)",
        reload_on_change=True,
    )
    window_start: int = ConfigField(
        title="Window Start",
        default=1,
        ge=1,
        le=APARENT2_WINDOW - 1,
        description="1-based position of each sequence's first nucleotide in the 205-nt model window",
    )
    padding: Aparent2Padding = ConfigField(
        title="Padding",
        default="construct",
        description="Fill 3' of short sequences: 'construct' (MPRA reporter sequence) or 'zeros'",
    )
    library: Aparent2Library = ConfigField(
        title="Library",
        default="array",
        description="MPRA library bias input; 'array' is upstream's choice for native sequences",
    )


class Aparent2Metrics(Metrics):
    """APARENT2 cleavage summary for one sequence."""

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "polya_usage": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "description": "Predicted fraction of transcripts cleaved within the input sequence.",
            "better_values_are": "higher",
        },
        "dominant_cleavage_pos": {
            "availability": "always",
            "type": "int",
            "min": 1,
            "max": APARENT2_WINDOW,
            "description": "1-based position of the last nucleotide before the poly(A) tail at the top site.",
            "better_values_are": "context-dependent",
        },
        "dominant_cleavage_prob": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "description": "Predicted probability of cleavage at the dominant position.",
            "better_values_are": "higher",
        },
    }
    primary_metric: str | None = Field(
        default="polya_usage", title="Primary Metric", description="Primary ranking metric"
    )
    polya_usage: float = Field(title="Poly(A) Usage", description="Predicted cleavage probability inside the sequence")
    dominant_cleavage_pos: int = Field(
        title="Dominant Cleavage Position", description="1-based last nucleotide before the tail at the top site"
    )
    dominant_cleavage_prob: float = Field(
        title="Dominant Cleavage Probability", description="Predicted cleavage probability at the dominant position"
    )


# Output:
class Aparent2CleavageResult(BaseModel):
    """Cleavage prediction for one sequence.

    Attributes:
        sequence (str): The scored sequence (uppercase, T for U).
        cleavage_probs (list[float]): Entry i-1 is the probability of cleavage right after nucleotide i
            (1-based), for every nucleotide whose 3' end lies inside the model window.
        distal_prob (float): Probability of cleavage downstream of the 205-nt window.
        metrics (Aparent2Metrics): Usage and dominant-site summary.
    """

    sequence: str = Field(title="Sequence", description="Scored sequence (uppercase, T for U)")
    cleavage_probs: list[float] = Field(
        title="Cleavage Probabilities", description="Per-nucleotide probability of cleavage right after it"
    )
    distal_prob: float = Field(title="Distal Probability", description="Probability of cleavage beyond the window")
    metrics: Aparent2Metrics = Field(title="Metrics", description="Usage and dominant-site summary")


class Aparent2CleavageOutput(BaseToolOutput):
    """Batch of APARENT2 predictions.

    Attributes:
        results (list[Aparent2CleavageResult]): One prediction per sequence, in input order.
        model_checkpoint (str): Checkpoint that produced the predictions.
    """

    results: list[Aparent2CleavageResult] = Field(title="Results", description="Per-sequence predictions, in order")
    model_checkpoint: str = Field(title="Model Checkpoint", description="Checkpoint that produced the predictions")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[Aparent2CleavageResult]:  # type: ignore[override]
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
        """Export predictions as JSON or a flat CSV table of the summary metrics."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    ["sequence", "polya_usage", "dominant_cleavage_pos", "dominant_cleavage_prob", "distal_prob"]
                )
                for result in self.results:
                    m = result.metrics
                    writer.writerow(
                        [
                            result.sequence,
                            m.polya_usage,
                            m.dominant_cleavage_pos,
                            m.dominant_cleavage_prob,
                            result.distal_prob,
                        ]
                    )
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
def build_window(sequence: str, window_start: int, padding: str) -> str:
    """Place a sequence in the 205-nt model window; 'N' marks all-zero positions.

    Args:
        sequence (str): Normalized sequence (A/C/G/T/N).
        window_start (int): 1-based window position of the sequence's first nucleotide.
        padding (str): 'construct' or 'zeros' for the positions 3' of the sequence.

    Returns:
        str: The 205-nt window.

    Raises:
        ValueError: If the sequence runs past the end of the window.
    """
    end = window_start - 1 + len(sequence)
    if end > APARENT2_WINDOW:
        raise ValueError(
            f"a {len(sequence)}-nt sequence starting at window position {window_start} ends at {end}; "
            f"the window is {APARENT2_WINDOW} nt"
        )
    tail = APARENT2_WINDOW - end
    downstream = ARRAY_CONSTRUCT_DOWNSTREAM[:tail] if padding == "construct" else "N" * tail
    return "N" * (window_start - 1) + sequence + downstream


def example_input() -> Aparent2CleavageInput:
    """Return a 120-nt human 3' end (PolyASite 2.0 site 1:6887898:+, cleavage after nucleotide 50)."""
    return Aparent2CleavageInput(
        sequences=[
            "ACCGAATGTTACTAAAAATGAAATAGAATAAAGTGACCTACTCTTGCCTCATCCGGAGTTATTACGAAGGAGCTCCGCAGCCTGACTGAGCTC"
            "TGGAGAGCAGGGCTCTGTGCACACGCC"
        ]
    )


@tool(
    key="aparent2-cleavage",
    label="APARENT2 Cleavage",
    category="sequence_scoring",
    input_class=Aparent2CleavageInput,
    config_class=Aparent2CleavageConfig,
    output_class=Aparent2CleavageOutput,
    metrics_class=Aparent2Metrics,
    description="Predict where a human pre-mRNA 3' end is cleaved and polyadenylated, at nucleotide resolution",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=20000,
    cacheable=True,
)
def run_aparent2_cleavage(
    inputs: Aparent2CleavageInput,
    config: Aparent2CleavageConfig,
    instance: Any = None,
) -> Aparent2CleavageOutput:
    """Predict per-nucleotide cleavage probabilities with APARENT2.

    Args:
        inputs (Aparent2CleavageInput): Sequences to score.
        config (Aparent2CleavageConfig): Checkpoint, window placement, padding and library bias.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        Aparent2CleavageOutput: Per-nucleotide cleavage probabilities, poly(A) usage and the dominant site.

    Raises:
        ValueError: If a sequence does not fit the window at ``window_start``.

    Example:
        >>> result = run_aparent2_cleavage(Aparent2CleavageInput(sequences=["A" * 120]))
        >>> result.results[0].metrics.dominant_cleavage_pos
    """
    windows = [build_window(sequence, config.window_start, config.padding) for sequence in inputs.sequences]
    logger.debug("Using standalone venv for APARENT2 scoring")
    payload = ToolInstance.dispatch(
        "aparent2",
        {"windows": windows, "model_checkpoint": config.model_checkpoint, "library": config.library, "device": "cpu"},
        instance=instance,
        config=config,
    )
    rows = payload["cleavage_probs"]
    if len(rows) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} APARENT2 predictions, got {len(rows)}")
    results = []
    offset = config.window_start - 1
    for sequence, probs in zip(inputs.sequences, rows, strict=True):
        if len(probs) != APARENT2_WINDOW + 1:
            raise ValueError(f"Expected {APARENT2_WINDOW + 1} cleavage probabilities, got {len(probs)}")
        # Output index j is cleavage right after window nucleotide j (1-based); index 205 is distal.
        last = min(len(sequence), APARENT2_WINDOW - 1 - offset)
        inside = [float(p) for p in probs[offset + 1 : offset + 1 + last]]
        best = max(range(len(inside)), key=inside.__getitem__)
        results.append(
            Aparent2CleavageResult(
                sequence=sequence,
                cleavage_probs=inside,
                distal_prob=float(probs[APARENT2_WINDOW]),
                metrics=Aparent2Metrics(
                    polya_usage=float(sum(inside)),
                    dominant_cleavage_pos=best + 1,
                    dominant_cleavage_prob=inside[best],
                ),
            )
        )
    return Aparent2CleavageOutput(
        results=results,
        model_checkpoint=config.model_checkpoint,
        metadata={
            "model_checkpoint": config.model_checkpoint,
            "window_start": config.window_start,
            "padding": config.padding,
            "library": config.library,
            "num_sequences": len(inputs.sequences),
        },
    )
