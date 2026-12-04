"""metapredict per-residue intrinsic disorder prediction for protein sequences."""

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

METAPREDICT_VERSION = "3.1.1"

_MAX_CHUNK_SIZE = 1000

# Default disorder cutoff of each network, from metapredict's ``parameters.py``.
_DEFAULT_THRESHOLDS: dict[str, float] = {"V1": 0.42, "V2": 0.5, "V3": 0.5}


class MetapredictDisorderInput(BaseToolInput):
    """Protein sequences to predict intrinsic disorder for.

    Attributes:
        sequences (list[str]): Protein sequences of the 20 canonical amino acids. Lowercase
            is accepted and uppercased. A single string is normalized to a one-element list.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences (20 canonical amino acids) to predict disorder for.",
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
        """Uppercase each sequence and reject empty or non-canonical ones, which metapredict cannot encode."""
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
                    "metapredict only encodes the 20 canonical amino acids"
                )
            normalized.append(sequence)
        return normalized

    def __len__(self) -> int:
        """Number of sequences."""
        return len(self.sequences)


class MetapredictDisorderConfig(BaseConfig):
    """metapredict network and IDR-calling settings.

    Attributes:
        model_checkpoint (Literal["V3", "V2", "V1"]): metapredict network version.
        disorder_threshold (float | None): Disorder score cutoff used to call IDRs. ``None``
            uses the network's own cutoff (0.5 for V3 and V2, 0.42 for V1).
        minimum_idr_size (int): Smallest IDR that can be called (a hard limit).
        minimum_folded_domain (int): Soft lower bound on folded-domain length used when
            closing gaps between disordered stretches.
        gap_closure (int): Largest gap of ordered residues closed between two disordered
            stretches.
    """

    model_checkpoint: Literal["V3", "V2", "V1"] = ConfigField(
        default="V3",
        title="Network Version",
        description="metapredict network: V3 (current default), V2, or V1 (the original 'legacy' network).",
    )
    disorder_threshold: float | None = ConfigField(
        default=None,
        ge=0.0,
        le=1.0,
        title="Disorder Threshold",
        description="Score cutoff for calling IDRs; None uses the network default (0.5 V3/V2, 0.42 V1).",
    )
    minimum_idr_size: int = ConfigField(
        default=12,
        ge=1,
        title="Minimum IDR Size",
        description="Smallest IDR (residues) that can be called; a hard limit.",
    )
    minimum_folded_domain: int = ConfigField(
        default=50,
        ge=1,
        title="Minimum Folded Domain",
        description="Soft lower bound on folded-domain length used when merging disordered stretches.",
    )
    gap_closure: int = ConfigField(
        default=10,
        ge=0,
        title="Gap Closure",
        description="Largest run of ordered residues closed between two disordered stretches.",
    )

    @property
    def effective_disorder_threshold(self) -> float:
        """The cutoff actually applied: the configured one, else the network default."""
        if self.disorder_threshold is not None:
            return self.disorder_threshold
        return _DEFAULT_THRESHOLDS[self.model_checkpoint]


class MetapredictDisorderMetrics(Metrics):
    """Per-sequence disorder summary metrics.

    Metrics documented in ``metric_spec``:
        mean_disorder (float): Mean per-residue disorder score, in [0, 1].
        fraction_disordered (float): Fraction of residues inside called IDRs, in [0, 1].
        num_idrs (int): Number of called IDRs.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "mean_disorder": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "description": "Mean per-residue disorder score.",
            "better_values_are": "context-dependent",
        },
        "fraction_disordered": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "description": "Fraction of residues inside called IDRs.",
            "better_values_are": "context-dependent",
        },
        "num_idrs": {
            "availability": "always",
            "type": "int",
            "min": 0,
            "max": None,
            "description": "Number of called IDRs.",
            "better_values_are": "context-dependent",
        },
    }
    primary_metric: str | None = Field(
        default="mean_disorder", title="Primary Metric", description="Headline metric; mean disorder score."
    )


class MetapredictRegion(BaseModel):
    """One called region, in 1-indexed inclusive coordinates.

    Attributes:
        start (int): First residue of the region (1-indexed).
        end (int): Last residue of the region (1-indexed, inclusive).
        sequence (str): Residues of the region.
    """

    start: int = Field(title="Start", description="First residue of the region (1-indexed).")
    end: int = Field(title="End", description="Last residue of the region (1-indexed, inclusive).")
    sequence: str = Field(title="Sequence", description="Residues of the region.")


class MetapredictDisorderResult(BaseModel):
    """Disorder prediction for one sequence.

    Attributes:
        sequence (str): The scored sequence.
        disorder (list[float]): Per-residue disorder scores in [0, 1], rounded to 4 decimals.
        disordered_regions (list[MetapredictRegion]): Called IDRs.
        folded_regions (list[MetapredictRegion]): Called folded domains.
        metrics (MetapredictDisorderMetrics): Summary metrics.
    """

    sequence: str = Field(title="Sequence", description="The scored protein sequence.")
    disorder: list[float] = Field(
        title="Disorder Scores", description="Per-residue disorder scores in [0, 1], index-aligned with the sequence."
    )
    disordered_regions: list[MetapredictRegion] = Field(
        title="Disordered Regions", description="Called IDRs, 1-indexed inclusive."
    )
    folded_regions: list[MetapredictRegion] = Field(
        title="Folded Regions", description="Called folded domains, 1-indexed inclusive."
    )
    metrics: MetapredictDisorderMetrics = Field(title="Metrics", description="Per-sequence disorder summary.")


class MetapredictDisorderOutput(BaseToolOutput):
    """Batch of metapredict disorder predictions.

    Attributes:
        results (list[MetapredictDisorderResult]): One prediction per input sequence, in input order.
        model_checkpoint (str): Network version used.
        disorder_threshold (float): IDR cutoff applied.
        metapredict_version (str): Pinned metapredict package version.
    """

    results: list[MetapredictDisorderResult] = Field(
        title="Results", description="One prediction per input sequence, in input order."
    )
    model_checkpoint: str = Field(title="Network Version", description="metapredict network version used.")
    disorder_threshold: float = Field(title="Disorder Threshold", description="IDR score cutoff applied.")
    metapredict_version: str = Field(title="metapredict Version", description="Pinned metapredict package version.")

    def __len__(self) -> int:
        """Number of sequences scored."""
        return len(self.results)

    def __iter__(self) -> Iterator[MetapredictDisorderResult]:  # type: ignore[override]
        """Iterate over per-sequence results."""
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Supported export formats."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Default export format."""
        return "json"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Write the full results as JSON, or one row per residue as CSV."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Unsupported format: {file_format}")
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sequence_index", "position", "residue", "disorder", "in_idr"])
            for index, result in enumerate(self.results):
                in_idr = [False] * len(result.sequence)
                for region in result.disordered_regions:
                    for position in range(region.start - 1, region.end):
                        in_idr[position] = True
                for position, (residue, score) in enumerate(zip(result.sequence, result.disorder, strict=True)):
                    writer.writerow([index, position + 1, residue, score, in_idr[position]])


def _regions(sequence: str, boundaries: list[list[int]]) -> list[MetapredictRegion]:
    """Convert metapredict's 0-indexed half-open boundaries to 1-indexed inclusive regions."""
    return [MetapredictRegion(start=start + 1, end=end, sequence=sequence[start:end]) for start, end in boundaries]


def example_input() -> MetapredictDisorderInput:
    """Human alpha-synuclein (UniProt P37840), whose acidic C-terminal tail is a well-known IDR."""
    return MetapredictDisorderInput(
        sequences=[
            "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAA"
            "TGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
        ]
    )


@tool(
    key="metapredict-disorder",
    label="metapredict Disorder",
    category="protein_property",
    input_class=MetapredictDisorderInput,
    config_class=MetapredictDisorderConfig,
    output_class=MetapredictDisorderOutput,
    metrics_class=MetapredictDisorderMetrics,
    description="Predict per-residue intrinsic disorder and IDR boundaries of proteins with metapredict",
    uses_gpu=False,
    example_input=example_input,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=_MAX_CHUNK_SIZE,
)
def run_metapredict_disorder(
    inputs: MetapredictDisorderInput,
    config: MetapredictDisorderConfig,
    instance: Any = None,
) -> MetapredictDisorderOutput:
    """Predict per-residue disorder scores and IDR / folded-domain boundaries with metapredict.

    Args:
        inputs (MetapredictDisorderInput): Protein sequences to score.
        config (MetapredictDisorderConfig): Network version and IDR-calling settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        MetapredictDisorderOutput: One result per input sequence, in input order.

    Example:
        >>> out = run_metapredict_disorder(MetapredictDisorderInput(sequences=["MDVFMKGLSKAKEGVV"]))
        >>> len(out.results[0].disorder)
        16
    """
    threshold = config.effective_disorder_threshold
    logger.debug("Using local venv for metapredict disorder prediction")
    output_data = ToolInstance.dispatch(
        "metapredict",
        {
            "operation": "predict_disorder",
            "sequences": inputs.sequences,
            "version": config.model_checkpoint,
            "disorder_threshold": threshold,
            "minimum_idr_size": config.minimum_idr_size,
            "minimum_folded_domain": config.minimum_folded_domain,
            "gap_closure": config.gap_closure,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )

    predictions = output_data["predictions"]
    if len(predictions) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} metapredict predictions, got {len(predictions)}")

    results = []
    for sequence, prediction in zip(inputs.sequences, predictions, strict=True):
        disorder = [float(score) for score in prediction["disorder"]]
        if len(disorder) != len(sequence):
            raise ValueError(f"metapredict returned {len(disorder)} scores for a {len(sequence)}-residue sequence")
        idrs = _regions(sequence, prediction["disordered_domain_boundaries"])
        folded = _regions(sequence, prediction["folded_domain_boundaries"])
        # Metric values live in the Metrics extras, so they are passed as untyped kwargs.
        summary: dict[str, Any] = {
            "mean_disorder": sum(disorder) / len(disorder),
            "fraction_disordered": sum(region.end - region.start + 1 for region in idrs) / len(sequence),
            "num_idrs": len(idrs),
        }
        results.append(
            MetapredictDisorderResult(
                sequence=sequence,
                disorder=disorder,
                disordered_regions=idrs,
                folded_regions=folded,
                metrics=MetapredictDisorderMetrics(**summary),
            )
        )

    return MetapredictDisorderOutput(
        results=results,
        model_checkpoint=config.model_checkpoint,
        disorder_threshold=threshold,
        metapredict_version=METAPREDICT_VERSION,
        metadata={
            "num_sequences": len(inputs.sequences),
            "model_checkpoint": config.model_checkpoint,
            "disorder_threshold": threshold,
            "metapredict_version": METAPREDICT_VERSION,
        },
    )
