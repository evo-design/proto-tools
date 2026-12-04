"""Predict RNA secondary structures including pseudoknots with IPknot."""

import csv
import json
import logging
import re
from collections.abc import Iterator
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

IPKNOT_VERSION = "1.1.0"

_VALID_NUCLEOTIDES = frozenset("ACGUN")
_THRESHOLD_LEVEL = re.compile(r"^(auto|\d*\.?\d+(_\d*\.?\d+)*)$")


# ============================================================================
# Data Models
# ============================================================================
# Input:
class IPknotPredictionInput(BaseToolInput):
    """Input for IPknot pseudoknot-aware secondary structure prediction.

    Attributes:
        sequences (list[str]): RNA sequences to fold (A, C, G, U, N; any case). T is
            converted to U before folding.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="RNA sequences to fold (A/C/G/U/N, any case; T is read as U)",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_list(cls, value: Any) -> Any:
        """Normalize a single sequence to a one-item batch."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase, convert T to U, and reject empty or non-nucleotide sequences."""
        normalized = []
        for index, sequence in enumerate(sequences):
            rna = sequence.upper().replace("T", "U")
            if not rna:
                raise ValueError(f"sequences[{index}] is empty")
            invalid = sorted(set(rna) - _VALID_NUCLEOTIDES)
            if invalid:
                raise ValueError(f"sequences[{index}] contains invalid nucleotide characters: {', '.join(invalid)}")
            normalized.append(rna)
        return normalized

    def __len__(self) -> int:
        return len(self.sequences)


# Output:
class IPknotResult(BaseModel):
    """Predicted structure for one sequence.

    Attributes:
        sequence (str): The folded RNA sequence (uppercase, T converted to U).
        structure (str): Predicted structure in extended dot-bracket notation.
    """

    sequence: str = Field(title="Sequence", description="Folded RNA sequence (uppercase, T converted to U)")
    structure: str = Field(
        title="Structure",
        description="Extended dot-bracket structure; '()' is level 1, '[]' level 2, '{}' level 3 (pseudoknots)",
    )


# Output:
class IPknotPredictionOutput(BaseToolOutput):
    """Output of IPknot structure prediction.

    Attributes:
        results (list[IPknotResult]): One prediction per input sequence, in input order.
        metadata (dict[str, Any]): IPknot version and the parameters used.
    """

    results: list[IPknotResult] = Field(title="Results", description="One prediction per input sequence")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[IPknotResult]:  # type: ignore[override]
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["csv", "json", "fasta"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence", "structure"])
                for result in self.results:
                    writer.writerow([result.sequence, result.structure])
        elif file_format == "json":
            path.write_text(json.dumps([result.model_dump() for result in self.results], indent=2))
        elif file_format == "fasta":
            with open(path, "w") as handle:
                for index, result in enumerate(self.results):
                    handle.write(f">seq_{index}\n{result.sequence}\n{result.structure}\n")
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class IPknotPredictionConfig(BaseConfig):
    """Configuration for IPknot structure prediction.

    Attributes:
        model (Literal["LinearPartition-C", "LinearPartition-V", "Boltzmann", "ViennaRNA", "CONTRAfold"]):
            Base-pairing probability model (``-e``).
        thresholds (list[str]): Base-pairing probability threshold per pseudoknot level (``-t``).
        refinement (int): Number of iterative refinement rounds (``-r``).
        allow_isolated (bool): Allow isolated base pairs (``-i``).
        levelwise (bool): Perform the levelwise prediction (``-u`` disables it).
        beam_size (int): LinearPartition beam size (``--beam-size``); 0 disables pruning.
    """

    model: Literal["LinearPartition-C", "LinearPartition-V", "Boltzmann", "ViennaRNA", "CONTRAfold"] = ConfigField(
        title="Probability Model",
        default="LinearPartition-C",
        description="Base-pairing probability model (-e); LinearPartition-C is IPknot's default",
    )
    thresholds: list[str] = ConfigField(
        title="Level Thresholds",
        default=["auto", "auto"],
        min_length=1,
        description="Per-level pair-probability threshold: a value, '_'-joined candidates, or 'auto' (-t)",
    )
    refinement: int = ConfigField(
        title="Refinement Rounds",
        default=1,
        ge=0,
        description="Number of iterative refinement rounds of the pair probabilities (-r)",
    )
    allow_isolated: bool = ConfigField(
        title="Allow Isolated Pairs",
        default=False,
        description="Allow isolated (lonely) base pairs (-i)",
    )
    levelwise: bool = ConfigField(
        title="Levelwise Prediction",
        default=True,
        description="Predict pseudoknot levels one at a time; False passes -u",
    )
    beam_size: int = ConfigField(
        title="Beam Size",
        default=100,
        ge=0,
        description="LinearPartition beam size (--beam-size); 0 disables pruning; ignored by other models",
    )

    @field_validator("thresholds")
    @classmethod
    def validate_thresholds(cls, thresholds: list[str]) -> list[str]:
        """Require each level to be 'auto' or '_'-joined probabilities in (0, 1]."""
        for index, level in enumerate(thresholds):
            if not _THRESHOLD_LEVEL.match(level):
                raise ValueError(f"thresholds[{index}]={level!r} must be 'auto' or '_'-joined numbers like '0.5_0.25'")
            if level != "auto" and not all(0 < float(value) <= 1 for value in level.split("_")):
                raise ValueError(f"thresholds[{index}]={level!r} values must lie in (0, 1]")
        return thresholds


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> IPknotPredictionInput:
    """Return the HDV-like ribozyme from the IPknot README (drz_Ppac_1_1)."""
    return IPknotPredictionInput(
        sequences=[
            "GACUCGCUUGACUGUUCACCUCCCCGUGGUGCGAGUUGGACACCCACCACUCGCAUUCUUCACCUAUUGUUUAAUUGUGCUUGUGGUGGGUGACUGAGAAACAGUC"
        ]
    )


@tool(
    key="ipknot-prediction",
    label="IPknot Pseudoknot Structure Prediction",
    category="structure_prediction",
    input_class=IPknotPredictionInput,
    config_class=IPknotPredictionConfig,
    output_class=IPknotPredictionOutput,
    description="RNA secondary structure prediction including pseudoknots with IPknot integer programming",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=1000,
    cacheable=True,
)
def run_ipknot_prediction(
    inputs: IPknotPredictionInput,
    config: IPknotPredictionConfig,
    instance: Any = None,
) -> IPknotPredictionOutput:
    """Predict pseudoknotted RNA secondary structures with IPknot.

    Args:
        inputs (IPknotPredictionInput): RNA sequences to fold.
        config (IPknotPredictionConfig): IPknot model and decoding parameters.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        IPknotPredictionOutput: One extended dot-bracket structure per sequence.

    Example:
        >>> result = run_ipknot_prediction(IPknotPredictionInput(sequences=["GGGAAACCCAUAGCUUUUGCUAUGGG"]))
        >>> print(result.results[0].structure)
    """
    logger.debug("Using standalone venv for IPknot structure prediction")
    payload = ToolInstance.dispatch(
        "ipknot",
        {
            "operation": "predict",
            "sequences": inputs.sequences,
            "model": config.model,
            "thresholds": config.thresholds,
            "refinement": config.refinement,
            "allow_isolated": config.allow_isolated,
            "levelwise": config.levelwise,
            "beam_size": config.beam_size,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    records = payload["results"]
    if len(records) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} IPknot predictions, got {len(records)}")
    results = []
    for sequence, record in zip(inputs.sequences, records, strict=True):
        if record["sequence"] != sequence or len(record["structure"]) != len(sequence):
            raise ValueError("IPknot returned a prediction that does not match its input sequence")
        results.append(IPknotResult(**record))
    return IPknotPredictionOutput(
        results=results,
        metadata={
            "ipknot_version": IPKNOT_VERSION,
            "model": config.model,
            "thresholds": config.thresholds,
            "refinement": config.refinement,
            "allow_isolated": config.allow_isolated,
            "levelwise": config.levelwise,
            "beam_size": config.beam_size,
        },
    )
