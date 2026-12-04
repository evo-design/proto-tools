"""S4PRED single-sequence 3-state secondary-structure prediction."""

import logging
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# S4PRED reads the 20 canonical residues as themselves and every other character as one
# "unknown" token. Only these uppercase non-canonical codes are accepted, so that a lowercase
# sequence or a gap character is rejected instead of being read silently as unknown.
_NON_CANONICAL_AMINO_ACIDS = "XBZUO"
_ALLOWED_CHARACTERS = frozenset(PROTEIN_AMINO_ACIDS + _NON_CANONICAL_AMINO_ACIDS)

# Order of the three states in S4PRED's output and in ``S4PREDPrediction.probabilities``.
SS_STATES = ("C", "H", "E")


class S4PREDSecondaryStructureInput(BaseToolInput):
    """Input for S4PRED secondary-structure prediction.

    Attributes:
        sequences (list[str]): Protein sequences in uppercase one-letter code. The 20 canonical
            residues are read as themselves. ``X``, ``B``, ``Z``, ``U`` and ``O`` are read as
            S4PRED's single unknown-residue token. A single string is normalized to a
            one-element list.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences (uppercase one-letter code; X/B/Z/U/O read as unknown)",
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> Any:
        """Normalize a single sequence string into a one-element list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Require at least one non-empty sequence in the accepted alphabet."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            invalid = sorted(set(sequence) - _ALLOWED_CHARACTERS)
            if invalid:
                position = next(i for i, residue in enumerate(sequence, start=1) if residue not in _ALLOWED_CHARACTERS)
                raise ValueError(
                    f"sequences[{index}]: invalid character(s) {invalid} starting at position {position}. "
                    f"Use uppercase one-letter codes ({PROTEIN_AMINO_ACIDS} plus {_NON_CANONICAL_AMINO_ACIDS})."
                )
        return sequences


class S4PREDSecondaryStructureConfig(BaseConfig):
    """Configuration for S4PRED secondary-structure prediction.

    S4PRED exposes no model parameters. It always runs its five-model ensemble on one
    sequence at a time.

    Attributes:
        device (str): Device to run the model on. The ensemble is small enough to run on CPU.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run the model on (the ensemble also runs on 'cpu')",
        include_in_key=False,
    )


class S4PREDPrediction(Metrics):
    """S4PRED's prediction for one sequence, plus its secondary-structure composition.

    Metrics documented in ``metric_spec``:
        helix_fraction (float): Fraction of residues predicted helix (``H``).
        strand_fraction (float): Fraction of residues predicted strand (``E``).
        coil_fraction (float): Fraction of residues predicted coil (``C``).
        mean_confidence (float): Mean over residues of the probability of the predicted state.

    Attributes:
        sequence (str): The input sequence.
        secondary_structure (str): Predicted 3-state string over ``C`` (coil), ``H`` (helix) and
            ``E`` (strand), one character per residue.
        probabilities (list[list[float]]): Per-residue state probabilities, columns in
            ``C``, ``H``, ``E`` order, each row summing to 1.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "helix_fraction": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "context-dependent",
        },
        "strand_fraction": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "context-dependent",
        },
        "coil_fraction": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "context-dependent",
        },
        "mean_confidence": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
    }

    sequence: str = Field(title="Sequence", description="The input protein sequence")
    secondary_structure: str = Field(
        title="Secondary Structure",
        description="Predicted state per residue: C (coil), H (helix), E (strand)",
    )
    probabilities: list[list[float]] = Field(
        title="Probabilities",
        description="Per-residue state probabilities, columns ordered C, H, E",
    )


def _composition(secondary_structure: str, probabilities: list[list[float]]) -> dict[str, float]:
    """Summarize one prediction as state fractions and mean confidence."""
    length = len(secondary_structure)
    return {
        "helix_fraction": secondary_structure.count("H") / length,
        "strand_fraction": secondary_structure.count("E") / length,
        "coil_fraction": secondary_structure.count("C") / length,
        "mean_confidence": sum(max(row) for row in probabilities) / length,
    }


class S4PREDSecondaryStructureOutput(BaseToolOutput):
    """Output from S4PRED secondary-structure prediction.

    Attributes:
        predictions (list[S4PREDPrediction]): One prediction per input sequence, index-aligned
            with ``inputs.sequences``.
    """

    predictions: list[S4PREDPrediction] = Field(
        default_factory=list,
        title="Predictions",
        description="One prediction per input sequence, index-aligned with the inputs",
    )

    def __len__(self) -> int:
        """Number of sequences predicted."""
        return len(self.predictions)

    def __getitem__(self, index: int) -> S4PREDPrediction:
        """Get one sequence's prediction by index."""
        return self.predictions[index]

    @property
    def output_format_options(self) -> list[str]:
        """Valid file formats for exporting the predictions."""
        return ["csv", "fasta", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export file format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write per-residue rows (csv), sequence/structure pairs (fasta) or the full output (json)."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
        elif file_format == "fasta":
            # S4PRED's own "fas" layout: a header, the sequence, then the predicted states.
            lines = []
            for index, prediction in enumerate(self.predictions):
                lines += [f">seq_{index}", prediction.sequence, prediction.secondary_structure]
            path.write_text("\n".join(lines) + "\n")
        elif file_format == "csv":
            import csv

            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence_index", "position", "residue", "state", "p_coil", "p_helix", "p_strand"])
                for index, prediction in enumerate(self.predictions):
                    for position, (residue, state, probs) in enumerate(
                        zip(prediction.sequence, prediction.secondary_structure, prediction.probabilities, strict=True),
                        start=1,
                    ):
                        writer.writerow([index, position, residue, state, *probs])
        else:
            raise ValueError(f"Invalid file format: {file_format}")


def example_input() -> S4PREDSecondaryStructureInput:
    """Minimal valid input for testing and examples."""
    return S4PREDSecondaryStructureInput(
        sequences=[
            # Human ubiquitin (UniProt P0CG48, residues 1-76): mixed alpha/beta fold.
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
            # Sperm whale myoglobin (UniProt P02185, residues 2-154): all-alpha globin fold.
            "VLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASEDLKKHGVTVLTALGAILKKKGHHEAELKPLAQSHATKHKIPIKYLEFISEAIIHVLHSRHPGDFGADAQGAMNKALELFRKDIAAKYKELGYQG",
        ]
    )


@tool(
    key="s4pred-secondary-structure",
    label="S4PRED Secondary Structure",
    category="protein_property",
    input_class=S4PREDSecondaryStructureInput,
    config_class=S4PREDSecondaryStructureConfig,
    output_class=S4PREDSecondaryStructureOutput,
    metrics_class=S4PREDPrediction,
    description="Predict 3-state (coil/helix/strand) secondary structure from a single protein sequence",
    example_input=example_input,
    uses_gpu=True,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    max_chunk_size=256,
)
def run_s4pred_secondary_structure(
    inputs: S4PREDSecondaryStructureInput,
    config: S4PREDSecondaryStructureConfig,
    instance: Any = None,
) -> S4PREDSecondaryStructureOutput:
    """Predict 3-state secondary structure for protein sequences with S4PRED.

    S4PRED is an ensemble of five bidirectional GRU networks that predicts coil, helix or strand
    for each residue from the sequence alone, with no MSA or homology search. Each sequence is run
    on its own, as upstream does, so a prediction does not depend on the other sequences in the
    batch.

    Args:
        inputs (S4PREDSecondaryStructureInput): Protein sequences to predict.
        config (S4PREDSecondaryStructureConfig): Device selection.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        S4PREDSecondaryStructureOutput: One prediction per input sequence, with the state string,
            per-residue C/H/E probabilities, and the composition metrics.

    Example:
        >>> out = run_s4pred_secondary_structure(S4PREDSecondaryStructureInput(sequences=["MKTAYIAKQRQISFVKSHFSRQ"]))
        >>> set(out.predictions[0].secondary_structure) <= {"C", "H", "E"}
        True
    """
    logger.debug("Using local venv for S4PRED secondary-structure prediction")
    output_data = ToolInstance.dispatch(
        "s4pred",
        {
            "operation": "predict",
            "sequences": inputs.sequences,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )

    predictions = []
    for sequence, result in zip(inputs.sequences, output_data["predictions"], strict=True):
        secondary_structure = result["secondary_structure"]
        if len(secondary_structure) != len(sequence):
            raise ValueError(
                f"s4pred returned {len(secondary_structure)} states for a {len(sequence)}-residue sequence"
            )
        # Composition values land in the Metrics extras, so they are passed as untyped kwargs.
        metrics: dict[str, Any] = _composition(secondary_structure, result["probabilities"])
        predictions.append(
            S4PREDPrediction(
                sequence=sequence,
                secondary_structure=secondary_structure,
                probabilities=result["probabilities"],
                **metrics,
            )
        )

    return S4PREDSecondaryStructureOutput(
        predictions=predictions,
        metadata={"num_sequences": len(inputs.sequences)},
    )
