"""AIUPred per-residue protein disorder, binding and linker prediction."""

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# AIUPred's tokenizer alphabet: the 20 canonical amino acids plus ``X`` for an unknown residue.
AIUPRED_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

# Upstream calibrates the disorder score so that 0.5 is the optimal binarization cutoff.
DISORDER_CUTOFF = 0.5

_MAX_CHUNK_SIZE = 256


class AIUPredPredictInput(BaseToolInput):
    """Input for AIUPred disorder prediction.

    Attributes:
        sequences (list[str]): Protein sequences over the 20 canonical amino acids plus ``X``.
            A single string is normalized to a one-element list.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequence(s): 20 canonical amino acids plus X for an unknown residue.",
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
        """Reject empty input, empty sequences, and characters outside ``AIUPRED_ALPHABET``.

        Upstream silently maps any other character to ``X``. Rejecting them here keeps a typo or
        a lowercase sequence from being scored as a run of unknown residues.
        """
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            invalid = sorted(set(sequence) - set(AIUPRED_ALPHABET))
            if invalid:
                position = next(i for i, residue in enumerate(sequence, start=1) if residue in invalid)
                raise ValueError(
                    f"sequences[{index}]: invalid character(s) {invalid} starting at position {position}; "
                    f"AIUPred accepts uppercase {AIUPRED_ALPHABET}"
                )
        return sequences


class AIUPredPredictConfig(BaseConfig):
    """Configuration for AIUPred disorder prediction.

    Attributes:
        device (str): Device to run AIUPred on.
        predict_binding (bool): Also predict disordered binding regions (upstream ``-b``).
        predict_linker (bool): Also predict flexible linkers (upstream ``-l``).
        redox (bool): Also predict redox-sensitive disorder (upstream ``-r``).
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run AIUPred on; CPU works but is slower",
        include_in_key=False,
    )
    predict_binding: bool = ConfigField(
        title="Predict Binding",
        default=False,
        description="Also predict disordered binding-region propensity (AIUPred-binding, upstream -b)",
    )
    predict_linker: bool = ConfigField(
        title="Predict Linker",
        default=False,
        description="Also predict flexible-linker propensity (upstream -l)",
    )
    redox: bool = ConfigField(
        title="Redox Mode",
        default=False,
        description="Also predict redox-sensitive disorder from a Cys-to-Ser profile (upstream -r)",
    )


class AIUPredRegion(BaseModel):
    """A contiguous residue span, 1-indexed and inclusive.

    Attributes:
        start (int): First residue of the span (1-indexed).
        end (int): Last residue of the span (1-indexed, inclusive).
    """

    start: int = Field(title="Start", description="First residue of the span (1-indexed).", ge=1)
    end: int = Field(title="End", description="Last residue of the span (1-indexed, inclusive).", ge=1)


_AIUPRED_METRIC_SPEC: dict[str, MetricSpec] = {
    "mean_disorder": {
        "description": "Mean per-residue disorder score of the native sequence.",
        "availability": "always",
        "type": "float",
        "min": 0.0,
        "max": 1.0,
        "better_values_are": "context-dependent",
    },
    "disordered_fraction": {
        "description": "Fraction of residues with disorder score >= 0.5, the calibrated cutoff.",
        "availability": "always",
        "type": "float",
        "min": 0.0,
        "max": 1.0,
        "better_values_are": "context-dependent",
    },
    "mean_binding": {
        "description": "Mean per-residue disordered-binding propensity.",
        "availability": "only when predict_binding is set",
        "type": "float",
        "min": 0.0,
        "max": 1.0,
        "better_values_are": "context-dependent",
    },
}


class AIUPredPrediction(Metrics):
    """Per-residue AIUPred profiles for one sequence, plus summary metrics.

    Profiles are index-aligned with ``sequence``: entry ``i`` scores residue ``i + 1``.

    Attributes:
        sequence (str): The scored sequence.
        disorder (list[float]): Disorder score of the native sequence per residue, in ``[0, 1]``.
        binding (list[float] | None): Disordered-binding propensity per residue, when requested.
        linker (list[float] | None): Flexible-linker propensity per residue, when requested.
        redox_plus_disorder (list[float] | None): Disorder of the Cys-to-Ser mutant, in redox mode.
        redox_regions (list[AIUPredRegion] | None): Redox-sensitive regions, in redox mode.
        primary_metric (str | None): Headline metric used to rank results.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = _AIUPRED_METRIC_SPEC
    primary_metric: str | None = Field(
        default="mean_disorder",
        title="Primary Metric",
        description="Headline metric used to rank results.",
    )
    sequence: str = Field(title="Sequence", description="The scored protein sequence.")
    disorder: list[float] = Field(
        title="Disorder",
        description="Per-residue disorder score of the native sequence; >= 0.5 is disordered.",
    )
    binding: list[float] | None = Field(
        default=None,
        title="Binding",
        description="Per-residue disordered-binding propensity; present when predict_binding is set.",
    )
    linker: list[float] | None = Field(
        default=None,
        title="Linker",
        description="Per-residue flexible-linker propensity; present when predict_linker is set.",
    )
    redox_plus_disorder: list[float] | None = Field(
        default=None,
        title="Redox-Plus Disorder",
        description="Per-residue disorder of the Cys-to-Ser mutant; present in redox mode.",
    )
    redox_regions: list[AIUPredRegion] | None = Field(
        default=None,
        title="Redox Regions",
        description="Redox-sensitive regions (1-indexed, inclusive); present in redox mode.",
    )


class AIUPredPredictOutput(BaseToolOutput):
    """Output from AIUPred disorder prediction.

    Attributes:
        predictions (list[AIUPredPrediction]): One entry per input sequence, index-aligned
            with ``inputs.sequences``.
    """

    predictions: list[AIUPredPrediction] = Field(
        title="Predictions",
        description="One per-residue prediction bundle per input sequence, in input order.",
    )

    def __len__(self) -> int:
        """Number of sequences scored."""
        return len(self.predictions)

    def __getitem__(self, index: int) -> AIUPredPrediction:
        """Get one sequence's prediction by index."""
        return self.predictions[index]

    @property
    def output_format_options(self) -> list[str]:
        """Valid file formats for exporting the predictions."""
        return ["tsv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export file format."""
        return "tsv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write one row per residue (TSV) or the full model (JSON) to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format != "tsv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        columns = [
            "sequence_index",
            "position",
            "residue",
            "disorder",
            "binding",
            "linker",
            "redox_plus_disorder",
            "redox_region",
        ]
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(columns)
            for sequence_index, prediction in enumerate(self.predictions):
                in_region = [False] * len(prediction.sequence)
                for region in prediction.redox_regions or []:
                    for position in range(region.start, region.end + 1):
                        in_region[position - 1] = True
                for offset, residue in enumerate(prediction.sequence):
                    writer.writerow(
                        [
                            sequence_index,
                            offset + 1,
                            residue,
                            prediction.disorder[offset],
                            "" if prediction.binding is None else prediction.binding[offset],
                            "" if prediction.linker is None else prediction.linker[offset],
                            "" if prediction.redox_plus_disorder is None else prediction.redox_plus_disorder[offset],
                            "" if prediction.redox_regions is None else int(in_region[offset]),
                        ]
                    )


def _summarize(disorder: list[float], binding: list[float] | None) -> dict[str, float]:
    """Summary metrics for one sequence's profiles."""
    metrics = {
        "mean_disorder": sum(disorder) / len(disorder),
        "disordered_fraction": sum(score >= DISORDER_CUTOFF for score in disorder) / len(disorder),
    }
    if binding is not None:
        metrics["mean_binding"] = sum(binding) / len(binding)
    return metrics


def example_input() -> AIUPredPredictInput:
    """Minimal valid input for testing and examples."""
    # Human p53 N-terminal transactivation domain (residues 1-60), which is intrinsically disordered.
    return AIUPredPredictInput(sequences=["MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"])


@tool(
    key="aiupred-predict",
    local_only=(
        "aiupred-predict runs the AIUPred package, whose ELTE academic license forbids redistributing "
        "it or offering it through a fee-paying service. Run locally with device='cuda' or 'cpu'."
    ),
    label="AIUPred Disorder Prediction",
    category="protein_property",
    input_class=AIUPredPredictInput,
    config_class=AIUPredPredictConfig,
    output_class=AIUPredPredictOutput,
    metrics_class=AIUPredPrediction,
    description="Predict per-residue protein disorder, disordered binding and linkers with AIUPred",
    example_input=example_input,
    uses_gpu=True,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    max_chunk_size=_MAX_CHUNK_SIZE,
)
def run_aiupred_predict(
    inputs: AIUPredPredictInput,
    config: AIUPredPredictConfig,
    instance: Any = None,
) -> AIUPredPredictOutput:
    """Predict per-residue intrinsic disorder with AIUPred.

    Every sequence gets a disorder profile. Binding, linker and redox profiles are added when
    their config flags are set, matching the upstream ``-b``, ``-l`` and ``-r`` options. In redox
    mode the linker profile is computed from the Cys-to-Ser disorder profile, as upstream does.

    Args:
        inputs (AIUPredPredictInput): Protein sequences to score.
        config (AIUPredPredictConfig): Which profiles to predict, and the device.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        AIUPredPredictOutput: One prediction bundle per input sequence, index-aligned with
            ``inputs.sequences``.

    Example:
        >>> out = run_aiupred_predict(AIUPredPredictInput(sequences=["MEEPQSDPSVEPPLSQETFSDLWKLLPENNV"]))
        >>> out.predictions[0].mean_disorder > 0.5
        True
    """
    logger.debug("Using local venv for aiupred prediction")
    output_data = ToolInstance.dispatch(
        "aiupred",
        {
            "operation": "predict",
            "sequences": inputs.sequences,
            "predict_binding": config.predict_binding,
            "predict_linker": config.predict_linker,
            "redox": config.redox,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )

    records = output_data["predictions"]
    if len(records) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} AIUPred predictions, got {len(records)}")

    predictions = []
    for sequence, record in zip(inputs.sequences, records, strict=True):
        regions = record.get("redox_regions")
        # Summary values land in the Metrics extras, so they are passed as untyped kwargs.
        metrics: dict[str, Any] = _summarize(record["disorder"], record.get("binding"))
        predictions.append(
            AIUPredPrediction(
                sequence=sequence,
                disorder=record["disorder"],
                binding=record.get("binding"),
                linker=record.get("linker"),
                redox_plus_disorder=record.get("redox_plus_disorder"),
                redox_regions=None if regions is None else [AIUPredRegion(start=s, end=e) for s, e in regions],
                **metrics,
            )
        )

    return AIUPredPredictOutput(
        predictions=predictions,
        metadata={
            "num_sequences": len(inputs.sequences),
            "predict_binding": config.predict_binding,
            "predict_linker": config.predict_linker,
            "redox": config.redox,
        },
    )
