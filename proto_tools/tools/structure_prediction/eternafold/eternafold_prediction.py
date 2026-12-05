"""Predict RNA secondary structures and base-pair probabilities with EternaFold."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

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

ETERNAFOLD_VERSION = "1.3.1"

_VALID_NUCLEOTIDES = frozenset("ACGUN")


# ============================================================================
# Data Models
# ============================================================================
# Input:
class EternaFoldPredictionInput(BaseToolInput):
    """Input for EternaFold secondary structure prediction.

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
class EternaFoldPairProbability(BaseModel):
    """Posterior probability that two positions pair.

    Attributes:
        i (int): 1-indexed 5' position of the pair.
        j (int): 1-indexed 3' position of the pair (``j > i``).
        probability (float): Posterior pairing probability under the EternaFold ensemble.
    """

    i: int = Field(title="Position i", description="1-indexed 5' position of the pair")
    j: int = Field(title="Position j", description="1-indexed 3' position of the pair (j > i)")
    probability: float = Field(title="Probability", description="Posterior probability that positions i and j pair")


# Output:
class EternaFoldResult(BaseModel):
    """Prediction for one sequence.

    Attributes:
        sequence (str): The folded RNA sequence (uppercase, T converted to U).
        structure (str): Predicted nested structure in dot-bracket notation.
        log_partition_coefficient (float): Natural log of the EternaFold partition function.
        pair_probabilities (list[EternaFoldPairProbability] | None): Pairs at or above the
            cutoff, when requested.
    """

    sequence: str = Field(title="Sequence", description="Folded RNA sequence (uppercase, T converted to U)")
    structure: str = Field(title="Structure", description="Predicted nested structure in dot-bracket notation")
    log_partition_coefficient: float = Field(
        title="Log Partition Coefficient",
        description="Natural log of the EternaFold partition function (model score units, not kcal/mol)",
    )
    pair_probabilities: list[EternaFoldPairProbability] | None = Field(
        default=None,
        title="Pair Probabilities",
        description="Sparse base-pair probabilities (i < j) at or above the cutoff; None unless requested",
    )


# Output:
class EternaFoldPredictionOutput(BaseToolOutput):
    """Output of EternaFold structure prediction.

    Attributes:
        results (list[EternaFoldResult]): One prediction per input sequence, in input order.
        metadata (dict[str, Any]): EternaFold version, parameter set and decoding settings.
    """

    results: list[EternaFoldResult] = Field(title="Results", description="One prediction per input sequence")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[EternaFoldResult]:  # type: ignore[override]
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
                writer.writerow(["sequence", "structure", "log_partition_coefficient"])
                for result in self.results:
                    writer.writerow([result.sequence, result.structure, result.log_partition_coefficient])
        elif file_format == "json":
            path.write_text(json.dumps([result.model_dump() for result in self.results], indent=2))
        elif file_format == "fasta":
            with open(path, "w") as handle:
                for index, result in enumerate(self.results):
                    handle.write(f">seq_{index} log_partition_coefficient={result.log_partition_coefficient}\n")
                    handle.write(f"{result.sequence}\n{result.structure}\n")
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class EternaFoldPredictionConfig(BaseConfig):
    """Configuration for EternaFold structure prediction.

    Attributes:
        estimator (Literal["mea", "centroid", "viterbi"]): Structure decoder: maximum expected
            accuracy (default), centroid (``--centroid``), or maximum-likelihood (``--viterbi``).
        gamma (float): Sensitivity/specificity trade-off for MEA and centroid decoding (``--gamma``).
        return_pair_probabilities (bool): Return sparse base-pair probabilities (``--posteriors``).
        pair_probability_cutoff (float): Smallest probability returned (``--posteriors`` cutoff).
    """

    estimator: Literal["mea", "centroid", "viterbi"] = ConfigField(
        title="Estimator",
        default="mea",
        description="Decoder: maximum expected accuracy, centroid (--centroid), or Viterbi (--viterbi)",
    )
    gamma: float = ConfigField(
        title="Gamma",
        default=6.0,
        ge=0.0,
        description="MEA/centroid sensitivity-specificity trade-off (--gamma); >1 favors more pairs",
    )
    return_pair_probabilities: bool = ConfigField(
        title="Return Pair Probabilities",
        default=False,
        description="Return sparse base-pair probabilities (--posteriors); not available with Viterbi",
    )
    pair_probability_cutoff: float = ConfigField(
        title="Pair Probability Cutoff",
        default=1e-5,
        ge=0.0,
        le=1.0,
        description="Smallest pair probability returned when return_pair_probabilities is set",
    )

    @model_validator(mode="after")
    def _posteriors_need_posterior_decoding(self) -> "EternaFoldPredictionConfig":
        """Reject pair probabilities with Viterbi decoding, which EternaFold does not allow."""
        if self.return_pair_probabilities and self.estimator == "viterbi":
            raise ValueError("return_pair_probabilities requires estimator='mea' or 'centroid', not 'viterbi'")
        return self


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> EternaFoldPredictionInput:
    """Return the hammerhead ribozyme from the EternaFold README (test.seq)."""
    return EternaFoldPredictionInput(sequences=["CGCUGUCUGUACUUGUAUCAGUACACUGACGAGUCCCUAAAGGACGAAACAGCG"])


@tool(
    key="eternafold-prediction",
    label="EternaFold Secondary Structure Prediction",
    category="structure_prediction",
    input_class=EternaFoldPredictionInput,
    config_class=EternaFoldPredictionConfig,
    output_class=EternaFoldPredictionOutput,
    description="RNA secondary structure and base-pair probabilities from EternaFold's multitask-trained model",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=1000,
    cacheable=True,
)
def run_eternafold_prediction(
    inputs: EternaFoldPredictionInput,
    config: EternaFoldPredictionConfig,
    instance: Any = None,
) -> EternaFoldPredictionOutput:
    """Predict RNA secondary structures with EternaFold.

    Args:
        inputs (EternaFoldPredictionInput): RNA sequences to fold.
        config (EternaFoldPredictionConfig): Decoder and output settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        EternaFoldPredictionOutput: One result per sequence with the dot-bracket structure, the
            log partition coefficient and, when requested, sparse base-pair probabilities.

    Example:
        >>> result = run_eternafold_prediction(EternaFoldPredictionInput(sequences=["GGGAAACCCAUAGCUUUUGCUAUGGG"]))
        >>> print(result.results[0].structure)
    """
    logger.debug("Using standalone venv for EternaFold structure prediction")
    payload = ToolInstance.dispatch(
        "eternafold",
        {
            "operation": "predict",
            "sequences": inputs.sequences,
            "estimator": config.estimator,
            "gamma": config.gamma,
            "return_pair_probabilities": config.return_pair_probabilities,
            "pair_probability_cutoff": config.pair_probability_cutoff,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    records = payload["results"]
    if len(records) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} EternaFold predictions, got {len(records)}")
    results = []
    for sequence, record in zip(inputs.sequences, records, strict=True):
        if record["sequence"] != sequence or len(record["structure"]) != len(sequence):
            raise ValueError("EternaFold returned a prediction that does not match its input sequence")
        results.append(EternaFoldResult(**record))
    return EternaFoldPredictionOutput(
        results=results,
        metadata={
            "eternafold_version": ETERNAFOLD_VERSION,
            "parameters": "EternaFoldParams.v1",
            "estimator": config.estimator,
            "gamma": config.gamma,
            "return_pair_probabilities": config.return_pair_probabilities,
            "pair_probability_cutoff": config.pair_probability_cutoff,
        },
    )
