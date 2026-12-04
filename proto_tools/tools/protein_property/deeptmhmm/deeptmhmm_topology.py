"""DeepTMHMM 2 transmembrane topology and membrane-type prediction for protein sequences."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

DEEPTMHMM2_COMMIT = "526f6c60f93c0868c7315413da8e669d12373cc3"

_MAX_CHUNK_SIZE = 64

# Segment names DeepTMHMM 2 counts as transmembrane regions in its GFF3 "Number of predicted TMRs" line.
_TM_SEGMENT_NAMES = ("TMhelix", "Beta sheet")

ProteinType = Literal[
    "Globular",
    "Globular + SP",
    "Globular + TP",
    "Alpha TM",
    "Alpha TM + SP",
    "Alpha TM + TP",
    "Beta Barrel",
]


class DeepTMHMMTopologyInput(BaseToolInput):
    """Protein sequences to predict transmembrane topology for.

    Attributes:
        sequences (list[str]): Protein sequences of the 20 canonical amino acids. Lowercase
            is accepted and uppercased. A single string is normalized to a one-element list.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences (20 canonical amino acids) to predict topology for.",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> Any:
        """Normalize a single sequence into a one-element list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase each sequence and reject empty or non-canonical ones."""
        normalized = []
        for index, raw in enumerate(sequences):
            sequence = raw.strip().upper()
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            invalid = sorted(set(sequence) - set(PROTEIN_AMINO_ACIDS))
            if invalid:
                first = next(i for i, aa in enumerate(sequence, start=1) if aa in invalid)
                raise ValueError(
                    f"sequences[{index}]: non-canonical residue(s) {invalid} starting at position {first}; "
                    "only the 20 canonical amino acids are accepted"
                )
            normalized.append(sequence)
        return normalized

    def __len__(self) -> int:
        """Number of sequences."""
        return len(self.sequences)


class DeepTMHMMTopologyConfig(BaseConfig):
    """DeepTMHMM 2 settings.

    Attributes:
        simplify_io (bool): Label non-membrane residues with generic inside/outside (``I``/``O``)
            instead of membrane-specific side characters.
        device (str): Device to run the ESM-2 backbone and DeepTMHMM 2 ensemble on.
    """

    simplify_io: bool = ConfigField(
        default=False,
        title="Simplify Inside/Outside",
        description="Use generic I/O side labels instead of membrane-specific characters (upstream --simplify-io).",
    )
    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run the model on ('cuda' or 'cpu').",
        include_in_key=False,
    )


class DeepTMHMMTopologyMetrics(Metrics):
    """Per-sequence topology summary metrics."""

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "num_tm_segments": {
            "availability": "always",
            "type": "int",
            "min": 0,
            "max": None,
            "description": "Number of transmembrane helices plus beta strands.",
            "better_values_are": "context-dependent",
        },
        "fraction_membrane": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "description": "Fraction of residues inside transmembrane segments.",
            "better_values_are": "context-dependent",
        },
    }
    primary_metric: str | None = Field(
        default="num_tm_segments", title="Primary Metric", description="Headline metric; transmembrane segment count."
    )
    num_tm_segments: int = Field(
        title="TM Segment Count", description="Number of transmembrane helices plus beta strands."
    )
    fraction_membrane: float = Field(
        title="Fraction Membrane", description="Fraction of residues inside transmembrane segments."
    )


class DeepTMHMMSegment(BaseModel):
    """One contiguous topology segment, in 1-indexed inclusive coordinates.

    Attributes:
        name (str): Region name as DeepTMHMM 2 reports it, such as ``TMhelix``, ``signal``,
            ``Beta sheet``, ``inside``/``outside`` or a membrane-specific side such as
            ``Cytoplasmic``.
        start (int): First residue of the segment (1-indexed).
        end (int): Last residue of the segment (1-indexed, inclusive).
    """

    name: str = Field(title="Name", description="Region name, e.g. TMhelix, signal, Beta sheet, Cytoplasmic.")
    start: int = Field(title="Start", description="First residue of the segment (1-indexed).")
    end: int = Field(title="End", description="Last residue of the segment (1-indexed, inclusive).")


class DeepTMHMMPrediction(BaseModel):
    """DeepTMHMM 2 prediction for one sequence.

    Attributes:
        sequence (str): The scored sequence.
        protein_type (ProteinType): Structural class, such as ``Alpha TM`` or ``Globular + SP``.
        topology (str): Per-residue topology string, index-aligned with the sequence.
        segments (list[DeepTMHMMSegment]): Contiguous topology segments.
        membrane_types (list[str]): Predicted membrane environment(s); empty for non-TM proteins.
        membrane_type_probabilities (dict[str, float]): Ensemble probability of each supported
            membrane type; all zero for non-TM proteins.
        metrics (DeepTMHMMTopologyMetrics): Summary metrics.
    """

    sequence: str = Field(title="Sequence", description="The scored protein sequence.")
    protein_type: ProteinType = Field(title="Protein Type", description="Structural class, e.g. Alpha TM, Globular.")
    topology: str = Field(title="Topology", description="Per-residue topology labels, index-aligned with the sequence.")
    segments: list[DeepTMHMMSegment] = Field(
        title="Segments", description="Contiguous topology segments, 1-indexed inclusive."
    )
    membrane_types: list[str] = Field(
        title="Membrane Types", description="Predicted membrane environment(s); empty for non-TM proteins."
    )
    membrane_type_probabilities: dict[str, float] = Field(
        title="Membrane Type Probabilities", description="Ensemble probability per supported membrane type."
    )
    metrics: DeepTMHMMTopologyMetrics = Field(title="Metrics", description="Per-sequence topology summary.")


class DeepTMHMMTopologyOutput(BaseToolOutput):
    """Batch of DeepTMHMM 2 topology predictions.

    Attributes:
        predictions (list[DeepTMHMMPrediction]): One prediction per input sequence, in input order.
        deeptmhmm2_commit (str): Pinned DeepTMHMM 2 source and checkpoint commit.
    """

    predictions: list[DeepTMHMMPrediction] = Field(
        title="Predictions", description="One prediction per input sequence, in input order."
    )
    deeptmhmm2_commit: str = Field(
        title="DeepTMHMM 2 Commit", description="Pinned upstream commit of the code and checkpoints."
    )

    def __len__(self) -> int:
        """Number of sequences scored."""
        return len(self.predictions)

    def __iter__(self) -> Iterator[DeepTMHMMPrediction]:  # type: ignore[override]
        """Iterate over per-sequence predictions."""
        return iter(self.predictions)

    @property
    def output_format_options(self) -> list[str]:
        """Supported export formats."""
        return ["json", "csv", "gff3"]

    @property
    def output_format_default(self) -> str:
        """Default export format."""
        return "json"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Write the predictions as JSON, one row per segment as CSV, or GFF3 like upstream ``TMRs.gff3``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "csv":
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence_index", "protein_type", "segment", "start", "end"])
                for index, prediction in enumerate(self.predictions):
                    for segment in prediction.segments:
                        writer.writerow([index, prediction.protein_type, segment.name, segment.start, segment.end])
            return
        if file_format != "gff3":
            raise ValueError(f"Unsupported format: {file_format}")
        lines = ["##gff-version 3"]
        for index, prediction in enumerate(self.predictions):
            seq_id = f"seq_{index}"
            lines.append(f"## {seq_id} Length: {len(prediction.sequence)}")
            lines.append(f"## {seq_id} Number of predicted TMRs: {prediction.metrics.num_tm_segments}")
            lines.extend(
                f"{seq_id}\tDeepTM\t{segment.name}\t{segment.start}\t{segment.end}\t.\t.\t.\t."
                for segment in prediction.segments
            )
            lines.append("//")
        path.write_text("\n".join(lines) + "\n")


def _prediction(sequence: str, record: dict[str, Any]) -> DeepTMHMMPrediction:
    """Build one typed prediction from a worker record, checking its alignment with the sequence."""
    topology = record["topology_string"]
    if len(topology) != len(sequence):
        raise ValueError(
            f"DeepTMHMM 2 returned a {len(topology)}-residue topology for a {len(sequence)}-residue sequence"
        )
    segments = [DeepTMHMMSegment(name=name, start=int(start), end=int(end)) for name, start, end in record["segments"]]
    tm_segments = [segment for segment in segments if segment.name in _TM_SEGMENT_NAMES]
    return DeepTMHMMPrediction(
        sequence=sequence,
        protein_type=record["type"],
        topology=topology,
        segments=segments,
        membrane_types=list(record["membrane_types"]),
        membrane_type_probabilities={name: float(p) for name, p in record["membrane_type_probabilities"].items()},
        metrics=DeepTMHMMTopologyMetrics(
            num_tm_segments=len(tm_segments),
            fraction_membrane=sum(segment.end - segment.start + 1 for segment in tm_segments) / len(sequence),
        ),
    )


def example_input() -> DeepTMHMMTopologyInput:
    """Bacteriorhodopsin (UniProt P02945, seven TM helices) and human ubiquitin (globular)."""
    return DeepTMHMMTopologyInput(
        sequences=[
            "MLELLPTAVEGVSQAQITGRPEWIWLALGTALMGLGTLYFLVKGMGVSDPDAKKFYAITTLVPAIAFTMYLSMLLGYGLTMVPFGGEQNPIYWARYAD"
            "WLFTTPLLLLDLALLVDADQGTILALVGADGIMIGTGLVGALTKVYSYRFVWWAISTAAMLYILYVLFFGFTSKAESMRPEVASTFKVLRNVTVVLW"
            "SAYPVVWLIGSEGAGIVPLNIETLLFMVLDVSAKVGFGLILLRSRAIFGEAEAPEPSAGDGAAATSD",
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        ]
    )


@tool(
    key="deeptmhmm-topology",
    label="DeepTMHMM 2 Topology",
    category="protein_property",
    input_class=DeepTMHMMTopologyInput,
    config_class=DeepTMHMMTopologyConfig,
    output_class=DeepTMHMMTopologyOutput,
    metrics_class=DeepTMHMMTopologyMetrics,
    description="Predict transmembrane topology, protein type and membrane type of proteins with DeepTMHMM 2",
    uses_gpu=True,
    example_input=example_input,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    max_chunk_size=_MAX_CHUNK_SIZE,
)
def run_deeptmhmm_topology(
    inputs: DeepTMHMMTopologyInput,
    config: DeepTMHMMTopologyConfig,
    instance: Any = None,
) -> DeepTMHMMTopologyOutput:
    """Predict per-residue topology, TM segments, protein type and membrane type with DeepTMHMM 2.

    Each sequence is embedded with ESM-2 (650M) and decoded by the five-model DeepTMHMM 2 CRF
    ensemble, exactly as upstream ``DeepTMHMM2.predict`` does.

    Args:
        inputs (DeepTMHMMTopologyInput): Protein sequences to score.
        config (DeepTMHMMTopologyConfig): Side-labeling and device settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepTMHMMTopologyOutput: One prediction per input sequence, in input order.

    Example:
        >>> out = run_deeptmhmm_topology(DeepTMHMMTopologyInput(sequences=["MQIFVKTLTGKTITLEVEPSDTIENVKAKIQ"]))
        >>> out.predictions[0].protein_type
        'Globular'
    """
    logger.debug("Using local venv for DeepTMHMM 2 topology prediction")
    output_data = ToolInstance.dispatch(
        "deeptmhmm",
        {
            "operation": "predict_topology",
            "sequences": inputs.sequences,
            "simplify_io": config.simplify_io,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )

    records = output_data["predictions"]
    if len(records) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} DeepTMHMM 2 predictions, got {len(records)}")
    predictions = [_prediction(sequence, record) for sequence, record in zip(inputs.sequences, records, strict=True)]

    return DeepTMHMMTopologyOutput(
        predictions=predictions,
        deeptmhmm2_commit=DEEPTMHMM2_COMMIT,
        metadata={
            "num_sequences": len(inputs.sequences),
            "simplify_io": config.simplify_io,
            "deeptmhmm2_commit": DEEPTMHMM2_COMMIT,
        },
    )
