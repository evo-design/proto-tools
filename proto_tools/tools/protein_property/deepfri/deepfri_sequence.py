"""DeepFRI sequence-based Gene Ontology and Enzyme Commission function prediction."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.device import RemoteDevice

logger = logging.getLogger(__name__)

DeepFRIOntology = Literal["mf", "bp", "cc", "ec"]

# Residue codes the DeepFRI one-hot encoder (``deepfrier.utils.seq2onehot``) accepts, minus its gap symbol.
DEEPFRI_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO")

# Upstream ``Predictor`` reports a term once its score reaches this fixed cutoff.
DEEPFRI_REPORT_THRESHOLD = 0.1

# Bundled checkpoint names downloaded by setup.sh; any other ``model_checkpoint`` value is a local directory.
_BUNDLED_CHECKPOINTS: frozenset[str] = frozenset({"newest"})


class DeepFRISequenceInput(BaseToolInput):
    """Protein sequences to annotate with DeepFRI's sequence-only (DeepCNN) models.

    Attributes:
        sequences (list[str]): Protein sequences in one-letter code. Lowercase is
            uppercased. A single string is normalized to a one-element list.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences (one-letter code) to annotate with GO terms / EC numbers",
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
        """Uppercase each sequence and reject empty ones or residues the encoder cannot read."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        normalized = []
        for index, sequence in enumerate(sequences):
            residues = sequence.strip().upper()
            if not residues:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            invalid = sorted(set(residues) - DEEPFRI_ALPHABET)
            if invalid:
                raise ValueError(
                    f"sequences[{index}]: invalid residue(s) {invalid}; DeepFRI accepts the 20 canonical "
                    "amino acids plus X, B, Z, U and O"
                )
            normalized.append(residues)
        return normalized

    def __len__(self) -> int:
        return len(self.sequences)


class DeepFRISequenceConfig(BaseConfig):
    """Configuration for DeepFRI sequence-based function prediction.

    Attributes:
        ontologies (list[DeepFRIOntology]): Which DeepCNN heads to run: ``mf`` (GO molecular
            function), ``bp`` (GO biological process), ``cc`` (GO cellular component) and
            ``ec`` (Enzyme Commission number). Defaults to ``["mf"]``, as upstream.
        include_all_scores (bool): Also return the score of every term in each head's
            vocabulary, not only the terms at or above the upstream 0.1 reporting cutoff.
        model_checkpoint (str): ``"newest"`` (the bundled DeepFRI release, downloaded by
            setup.sh) or a path to a directory holding ``DeepCNN-MERGED_{ontology}.hdf5`` and
            ``_model_params.json`` files with the upstream names.
    """

    ontologies: list[DeepFRIOntology] = ConfigField(
        default=["mf"],
        min_length=1,
        title="Ontologies",
        description="Heads to run: mf, bp, cc (GO aspects) and/or ec (Enzyme Commission)",
    )
    include_all_scores: bool = ConfigField(
        default=False,
        title="Include All Scores",
        description="Also return every term's score, not only those at or above the 0.1 cutoff",
    )
    model_checkpoint: str = ConfigField(
        default="newest",
        title="Model / Checkpoint",
        description="Bundled model name ('newest') or a path to a directory of DeepCNN .hdf5 files",
        reload_on_change=True,
    )

    @field_validator("ontologies")
    @classmethod
    def deduplicate_ontologies(cls, ontologies: list[str]) -> list[str]:
        """Drop repeated heads while keeping the order given."""
        return list(dict.fromkeys(ontologies))

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local checkpoint directory exists only on this machine, so no remote worker can read it."""
        if self.model_checkpoint not in _BUNDLED_CHECKPOINTS:
            return (
                "model_checkpoint points to a local directory. Use the bundled 'newest' model, "
                "or run locally with device='cpu'."
            )
        return None


class DeepFRIAnnotation(BaseModel):
    """One predicted GO term or EC number.

    Attributes:
        ontology (DeepFRIOntology): Head that produced the prediction.
        term (str): GO term ID (``GO:0005509``) or EC number (``3.4.21.4``).
        name (str): Term name as shipped with the model.
        score (float): Model probability in ``[0, 1]``.
    """

    ontology: DeepFRIOntology = Field(title="Ontology", description="Head that produced the prediction")
    term: str = Field(title="Term", description="GO term ID or EC number")
    name: str = Field(title="Name", description="Term name as shipped with the model")
    score: float = Field(title="Score", description="Model probability in [0, 1]")


class DeepFRISequencePrediction(BaseModel):
    """DeepFRI predictions for one sequence.

    Attributes:
        sequence (str): The annotated sequence.
        annotations (list[DeepFRIAnnotation]): Terms scoring at or above 0.1, sorted by
            descending score across all requested heads.
        all_scores (dict[str, dict[str, float]] | None): Per-head map from every term in the
            head's vocabulary to its score, when ``include_all_scores`` is set.
    """

    sequence: str = Field(title="Sequence", description="The annotated sequence")
    annotations: list[DeepFRIAnnotation] = Field(
        title="Annotations",
        description="Terms scoring at or above 0.1, sorted by descending score",
    )
    all_scores: dict[str, dict[str, float]] | None = Field(
        default=None,
        title="All Scores",
        description="Per-head map from every term to its score, if include_all_scores is set",
    )

    def top(self, ontology: DeepFRIOntology) -> DeepFRIAnnotation | None:
        """Return the highest-scoring reported annotation for one head, or ``None`` if none passed 0.1."""
        return next((item for item in self.annotations if item.ontology == ontology), None)


class DeepFRISequenceOutput(BaseToolOutput):
    """DeepFRI predictions, index-aligned with the input sequences.

    Attributes:
        predictions (list[DeepFRISequencePrediction]): One entry per input sequence.
    """

    predictions: list[DeepFRISequencePrediction] = Field(
        title="Predictions",
        description="One entry per input sequence, index-aligned with the inputs",
    )

    def __len__(self) -> int:
        return len(self.predictions)

    def __iter__(self) -> Iterator[DeepFRISequencePrediction]:  # type: ignore[override]
        return iter(self.predictions)

    def __getitem__(self, index: int) -> DeepFRISequencePrediction:
        return self.predictions[index]

    @property
    def output_format_options(self) -> list[str]:
        """Supported export formats."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write one row per reported annotation (CSV) or the full output (JSON)."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sequence_index", "ontology", "term", "name", "score"])
            for index, prediction in enumerate(self.predictions):
                for item in prediction.annotations:
                    writer.writerow([index, item.ontology, item.term, item.name, item.score])


def example_input() -> DeepFRISequenceInput:
    """Parvalbumin alpha (PDB 1S3P), the upstream README's sequence example."""
    return DeepFRISequenceInput(
        sequences=[
            "SMTDLLSAEDIKKAIGAFTAADSFDHKKFFQMVGLKKKSADDVKKVFHILDKDKDGFIDEDELGSILKGFSSDARDLSAKETKTLMAAGDKDGDGKIGVEEFSTLVAES"
        ]
    )


@tool(
    key="deepfri-sequence",
    label="DeepFRI Sequence Function Prediction",
    category="protein_property",
    input_class=DeepFRISequenceInput,
    config_class=DeepFRISequenceConfig,
    output_class=DeepFRISequenceOutput,
    description="Predict GO terms and EC numbers from protein sequence with DeepFRI's DeepCNN models",
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    max_chunk_size=1000,
)
def run_deepfri_sequence(
    inputs: DeepFRISequenceInput,
    config: DeepFRISequenceConfig,
    instance: Any = None,
) -> DeepFRISequenceOutput:
    """Predict Gene Ontology terms and EC numbers for protein sequences with DeepFRI.

    Runs the sequence-only DeepCNN head for each requested ontology on every sequence,
    exactly as upstream ``predict.py --seq`` does, and reports the terms that score at
    or above upstream's fixed 0.1 cutoff.

    Args:
        inputs (DeepFRISequenceInput): Sequences to annotate.
        config (DeepFRISequenceConfig): Heads to run and the checkpoint to load.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepFRISequenceOutput: One prediction per input sequence, index-aligned with the inputs.

    Example:
        >>> out = run_deepfri_sequence(example_input(), DeepFRISequenceConfig(ontologies=["mf"]))
        >>> out.predictions[0].top("mf").term
        'GO:0005509'
    """
    logger.debug("Using local venv for DeepFRI sequence prediction")
    output_data = ToolInstance.dispatch(
        "deepfri",
        {
            "operation": "predict_sequences",
            "sequences": inputs.sequences,
            "ontologies": config.ontologies,
            "model_checkpoint": config.model_checkpoint,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )

    heads = output_data["heads"]
    predictions = []
    for index, sequence in enumerate(inputs.sequences):
        annotations: list[DeepFRIAnnotation] = []
        all_scores: dict[str, dict[str, float]] = {}
        for ontology in config.ontologies:
            head = heads[ontology]
            scores = head["scores"][index]
            if len(scores) != len(head["terms"]):
                raise ValueError(
                    f"DeepFRI {ontology} head returned {len(scores)} scores for {len(head['terms'])} terms"
                )
            annotations.extend(
                DeepFRIAnnotation(ontology=ontology, term=term, name=name, score=score)
                for term, name, score in zip(head["terms"], head["names"], scores, strict=True)
                if score >= DEEPFRI_REPORT_THRESHOLD
            )
            if config.include_all_scores:
                all_scores[ontology] = dict(zip(head["terms"], scores, strict=True))
        annotations.sort(key=lambda item: item.score, reverse=True)
        predictions.append(
            DeepFRISequencePrediction(
                sequence=sequence,
                annotations=annotations,
                all_scores=all_scores if config.include_all_scores else None,
            )
        )

    return DeepFRISequenceOutput(
        predictions=predictions,
        metadata={
            "num_sequences": len(inputs.sequences),
            "ontologies": config.ontologies,
            "model_checkpoint": config.model_checkpoint,
            "report_threshold": DEEPFRI_REPORT_THRESHOLD,
        },
    )
