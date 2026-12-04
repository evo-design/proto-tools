"""DeepLoc 2.1 subcellular localization and membrane type prediction."""

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance

logger = logging.getLogger(__name__)

# Residue letters DeepLoc 2.1 tokenizes: the 20 canonical amino acids plus the ambiguity and rare codes
# its ESM-1b alphabet carries (ProtT5 maps U, Z, O and B to X itself).
_DEEPLOC2_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO")

DeepLoc2Localization = Literal[
    "Cytoplasm",
    "Nucleus",
    "Extracellular",
    "Cell membrane",
    "Mitochondrion",
    "Plastid",
    "Endoplasmic reticulum",
    "Lysosome/Vacuole",
    "Golgi apparatus",
    "Peroxisome",
]
DeepLoc2Signal = Literal[
    "Signal peptide",
    "Transmembrane domain",
    "Mitochondrial transit peptide",
    "Chloroplast transit peptide",
    "Thylakoid luminal transit peptide",
    "Nuclear localization signal",
    "Nuclear export signal",
    "Peroxisomal targeting signal",
]
DeepLoc2MembraneType = Literal["Peripheral", "Transmembrane", "Lipid anchor", "Soluble"]


class DeepLoc2Input(BaseToolInput):
    """Input for DeepLoc 2.1 prediction.

    Attributes:
        sequences (list[str]): Eukaryotic protein sequences in uppercase one-letter code. A single
            string is normalized to a one-element list. DeepLoc keeps the first and last half of the
            residues it can embed and drops the middle: 1,022 residues for ``Fast``, 4,000 for ``Accurate``.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Eukaryotic protein sequences (uppercase one-letter code) to classify.",
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_to_list(cls, value: Any) -> Any:
        """Normalize a single sequence string into a one-element list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def _validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Require a non-empty list of non-empty sequences in DeepLoc's residue alphabet."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            offenders = sorted(set(sequence) - _DEEPLOC2_ALPHABET)
            if offenders:
                raise ValueError(
                    f"sequences[{index}]: invalid character(s) {offenders}; DeepLoc 2.1 accepts uppercase "
                    f"one-letter amino acid codes ({''.join(sorted(_DEEPLOC2_ALPHABET))})"
                )
        return sequences


class DeepLoc2Config(BaseConfig):
    """Configuration for DeepLoc 2.1 prediction.

    Attributes:
        model (Literal["Fast", "Accurate"]): DeepLoc's ``-m`` option. ``Fast`` embeds with ESM-1b
            (650M parameters), ``Accurate`` with ProtT5-XL-UniRef50 (3B parameters, about 32 GB of
            memory), which DTU reports as slightly more accurate.
        device (str): Device to run DeepLoc on; CPU works but is slower.
    """

    model: Literal["Fast", "Accurate"] = ConfigField(
        title="Model",
        default="Fast",
        description="Fast (ESM-1b embeddings) or Accurate (ProtT5-XL, ~32 GB memory, slower)",
        reload_on_change=True,
    )
    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run DeepLoc on; CPU works but is slower",
        include_in_key=False,
    )


class DeepLoc2Prediction(BaseModel):
    """DeepLoc 2.1 prediction for one protein.

    Attributes:
        localizations (list[DeepLoc2Localization]): Predicted compartments. DeepLoc 2.1 is
            multi-label, and reports the top-scoring compartment when none clears its threshold.
        signals (list[DeepLoc2Signal]): Sorting signals the model found influential for the
            prediction. May be empty.
        membrane_types (list[DeepLoc2MembraneType]): Predicted membrane association types,
            with the top-scoring type reported when none clears its threshold.
        localization_probabilities (dict[str, float]): Probability for each of the 10 compartments.
        membrane_type_probabilities (dict[str, float]): Probability for each of the 4 membrane types.
    """

    localizations: list[DeepLoc2Localization] = Field(
        title="Localizations",
        description="Predicted compartments (multi-label; top compartment if none clears its threshold).",
    )
    signals: list[DeepLoc2Signal] = Field(
        title="Signals",
        description="Sorting signals that influenced the localization prediction; may be empty.",
    )
    membrane_types: list[DeepLoc2MembraneType] = Field(
        title="Membrane Types",
        description="Predicted membrane association types (top type if none clears its threshold).",
    )
    localization_probabilities: dict[str, float] = Field(
        title="Localization Probabilities",
        description="Probability per compartment, keyed by compartment name (4 decimals, as DeepLoc writes).",
    )
    membrane_type_probabilities: dict[str, float] = Field(
        title="Membrane Type Probabilities",
        description="Probability per membrane type, keyed by type name (4 decimals, as DeepLoc writes).",
    )


class DeepLoc2Output(BaseToolOutput):
    """Output from DeepLoc 2.1 prediction.

    Attributes:
        predictions (list[DeepLoc2Prediction]): One prediction per input sequence, index-aligned
            with ``inputs.sequences``.
    """

    predictions: list[DeepLoc2Prediction] = Field(
        title="Predictions",
        description="One prediction per input sequence, index-aligned with the inputs.",
    )

    def __len__(self) -> int:
        """Number of sequences classified."""
        return len(self.predictions)

    def __getitem__(self, index: int) -> DeepLoc2Prediction:
        """Get one sequence's prediction by index."""
        return self.predictions[index]

    @property
    def output_format_options(self) -> list[str]:
        """Valid file formats for exporting the predictions."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export file format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write one row per sequence, in DeepLoc's own column layout, to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        localization_names = list(self.predictions[0].localization_probabilities) if self.predictions else []
        membrane_names = list(self.predictions[0].membrane_type_probabilities) if self.predictions else []
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["index", "localizations", "signals", "membrane_types", *localization_names, *membrane_names]
            )
            for index, prediction in enumerate(self.predictions):
                writer.writerow(
                    [
                        index,
                        "|".join(prediction.localizations),
                        "|".join(prediction.signals),
                        "|".join(prediction.membrane_types),
                        *(prediction.localization_probabilities[name] for name in localization_names),
                        *(prediction.membrane_type_probabilities[name] for name in membrane_names),
                    ]
                )


def example_input() -> DeepLoc2Input:
    """Minimal valid input for testing and examples."""
    # Human insulin precursor (UniProt P01308), a secreted protein with an N-terminal signal peptide.
    return DeepLoc2Input(
        sequences=[
            "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
        ]
    )


@tool(
    key="deeploc2-predict",
    local_only=(
        "deeploc2-predict requires a local DeepLoc 2.1 package, whose academic license forbids "
        "transferring it to a remote worker. Run locally with device='cpu' or 'cuda'."
    ),
    label="DeepLoc 2.1 Localization",
    category="protein_property",
    input_class=DeepLoc2Input,
    config_class=DeepLoc2Config,
    output_class=DeepLoc2Output,
    description="Predict eukaryotic protein subcellular localization, sorting signals and membrane type with DeepLoc 2.1",
    example_input=example_input,
    uses_gpu=True,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    max_chunk_size=256,
)
def run_deeploc2_predict(
    inputs: DeepLoc2Input,
    config: DeepLoc2Config,
    instance: Any = None,
) -> DeepLoc2Output:
    """Predict subcellular localization, sorting signals and membrane type with DeepLoc 2.1.

    The worker runs DeepLoc's own prediction routine on the user-staged package (see the toolkit's
    ``SETUP.md``), keeping the embedding model and the five-fold classifier ensembles loaded
    between calls. Thresholds and the fallback to the top-scoring class are DeepLoc's.

    Args:
        inputs (DeepLoc2Input): Protein sequences to classify.
        config (DeepLoc2Config): Model choice and device.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepLoc2Output: One prediction per input sequence, index-aligned with ``inputs.sequences``.

    Example:
        >>> out = run_deeploc2_predict(example_input(), DeepLoc2Config())
        >>> "Extracellular" in out.predictions[0].localizations
        True
    """
    logger.debug("Using local venv for DeepLoc 2.1 prediction")
    output_data = ToolInstance.dispatch(
        "deeploc2",
        {
            "operation": "predict",
            "sequences": inputs.sequences,
            "model": config.model,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )

    predictions = [DeepLoc2Prediction(**record) for record in output_data["predictions"]]
    if len(predictions) != len(inputs.sequences):
        raise ValueError(f"DeepLoc 2.1 returned {len(predictions)} predictions for {len(inputs.sequences)} sequences")
    return DeepLoc2Output(
        predictions=predictions,
        metadata={"num_sequences": len(inputs.sequences), "model": config.model},
    )
