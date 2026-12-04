"""DeepSTABp protein melting temperature prediction."""

import logging
import os
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    PROTEIN_AMINO_ACIDS,
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    InputField,
    ToolInstance,
)
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# Bundled checkpoint names auto-downloaded by setup.sh; any other model_checkpoint value is a user path.
_BUNDLED_MODELS: frozenset[str] = frozenset({"deepstabp"})

# The 20 canonical residues plus the ambiguity codes DeepSTABp's web server accepts. B, Z, U, O and J
# are rewritten to X before embedding, as upstream does.
_ALLOWED_RESIDUES = frozenset(PROTEIN_AMINO_ACIDS + "XBZUOJ")

_MAX_CHUNK_SIZE = 64


# ============================================================================
# Data Models
# ============================================================================
class DeepSTABpPredictInput(BaseToolInput):
    """Input for DeepSTABp melting temperature prediction.

    Attributes:
        sequences (list[str]): Protein sequences to score. A single string is normalized to a
            one-element list. Letters are upper-cased; the 20 canonical residues and the codes
            X, B, Z, U, O and J are accepted (the last five are read as X, as upstream does).
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences; canonical residues plus X/B/Z/U/O/J (read as X).",
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> Any:
        """Normalize a single sequence to a list and upper-case every sequence."""
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list):
            return [seq.upper() if isinstance(seq, str) else seq for seq in value]
        return value

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Reject an empty list, empty sequences, and characters outside the accepted alphabet."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for idx, seq in enumerate(sequences):
            if not seq:
                raise ValueError(f"sequences[{idx}]: cannot be empty")
            invalid = sorted(set(seq) - _ALLOWED_RESIDUES)
            if invalid:
                raise ValueError(
                    f"sequences[{idx}]: invalid character(s) {invalid} starting at position "
                    f"{next(i for i, aa in enumerate(seq, start=1) if aa in invalid)}"
                )
        return sequences


class DeepSTABpPredictConfig(BaseConfig):
    """Configuration for DeepSTABp melting temperature prediction.

    DeepSTABp conditions its prediction on the source organism's growth temperature and on
    whether melting was measured in cell lysate or in intact cells, both shared by every
    sequence in a call (the upstream API takes one value of each per request).

    Attributes:
        growth_temperature (int): Optimal growth temperature of the source organism, in °C.
            Default 22, the DeepSTABp web server's default.
        measurement_condition (Literal["lysate", "cell"]): Experimental setting the predicted
            Tm refers to: thermal proteome profiling in cell lysate or in intact cells.
        model_checkpoint (str): Bundled checkpoint name (``"deepstabp"``, the published
            model downloaded by ``setup.sh``) or a path to a custom DeepSTABp Lightning
            ``.ckpt`` with the same architecture.
        batch_size (int): Sequences per ProtT5 forward pass.
        device (str): Device for inference.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run DeepSTABp inference on",
        include_in_key=False,
    )
    growth_temperature: int = ConfigField(
        title="Growth Temperature",
        default=22,
        description="Source organism's optimal growth temperature in °C; conditions the predicted Tm",
    )
    measurement_condition: Literal["lysate", "cell"] = ConfigField(
        title="Measurement Condition",
        default="lysate",
        description="Predict Tm as measured in cell lysate ('lysate') or in intact cells ('cell')",
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="deepstabp",
        description="Bundled checkpoint name ('deepstabp') or a path to a custom DeepSTABp .ckpt file.",
        reload_on_change=True,
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=1,
        ge=1,
        description="Sequences per ProtT5 forward pass; 1 matches upstream exactly, larger pads the batch",
        include_in_key=False,
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A custom checkpoint file exists only on this machine, so no remote worker can read it."""
        if self.model_checkpoint not in _BUNDLED_MODELS:
            return (
                "model_checkpoint points to a local file. "
                f"Use a bundled checkpoint name ({', '.join(sorted(_BUNDLED_MODELS))}), or run locally with "
                "device='cuda' or device='cpu'."
            )
        return None


class DeepSTABpMetrics(Metrics):
    """Per-sequence DeepSTABp prediction.

    Metrics documented in ``metric_spec``:
        melting_temperature (float): Predicted melting temperature (Tm) in °C under the
            configured growth temperature and measurement condition. Always present.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "melting_temperature": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted melting temperature in degrees Celsius.",
            "better_values_are": "higher",
        },
    }
    primary_metric: str | None = Field(
        default="melting_temperature",
        title="Primary Metric",
        description="Headline metric for ranking; defaults to melting_temperature",
    )


class DeepSTABpPredictOutput(BaseToolOutput):
    """Output from DeepSTABp melting temperature prediction.

    Attributes:
        results (list[DeepSTABpMetrics]): One prediction per input sequence, index-aligned
            with ``inputs.sequences``.
    """

    results: list[DeepSTABpMetrics] = Field(
        default_factory=list,
        title="Predictions",
        description="One melting temperature prediction per input sequence, in input order",
    )

    @property
    def output_format_options(self) -> list[str]:
        """Supported export formats."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export format."""
        return "csv"

    def _export_output(self, export_path: str | os.PathLike, file_format: str) -> None:  # type: ignore[type-arg]
        """Write one row per sequence to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Unsupported format: {file_format}")

        import csv

        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["index", "melting_temperature"])
            for index, result in enumerate(self.results):
                writer.writerow([index, result["melting_temperature"]])


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> DeepSTABpPredictInput:
    """Minimal valid input for testing and examples (the DeepSTABp web server's example)."""
    return DeepSTABpPredictInput(sequences=["MAQYHQQHEMKQTMAETQYVTAPPPMGYPVMMKDSPQTVQPPHEGQSKGSGGFLRGCLAAMCCCCVLDCVF"])


@tool(
    key="deepstabp-predict",
    label="DeepSTABp Melting Temperature",
    category="protein_property",
    input_class=DeepSTABpPredictInput,
    config_class=DeepSTABpPredictConfig,
    output_class=DeepSTABpPredictOutput,
    metrics_class=DeepSTABpMetrics,
    description="Predict protein melting temperature (Tm) from sequence with DeepSTABp",
    example_input=example_input,
    uses_gpu=True,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=_MAX_CHUNK_SIZE,
)
def run_deepstabp_predict(
    inputs: DeepSTABpPredictInput,
    config: DeepSTABpPredictConfig,
    instance: Any = None,
) -> DeepSTABpPredictOutput:
    """Predict protein melting temperatures with DeepSTABp.

    Each sequence is embedded with ProtT5-XL (mean over residues of the encoder's last hidden
    state), and DeepSTABp's MLP maps that embedding, the growth temperature and the
    measurement condition to a melting temperature in °C.

    Args:
        inputs (DeepSTABpPredictInput): Protein sequences to score.
        config (DeepSTABpPredictConfig): Growth temperature, measurement condition, checkpoint
            and runtime settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepSTABpPredictOutput: One ``DeepSTABpMetrics`` per input sequence, index-aligned with
            ``inputs.sequences``.

    Example:
        >>> inputs = DeepSTABpPredictInput(sequences=["MAQYHQQHEMKQTMAETQYVTAPPPMGYPVMMKDSPQTVQ"])
        >>> out = run_deepstabp_predict(inputs, DeepSTABpPredictConfig(growth_temperature=37))
        >>> out.results[0].melting_temperature
    """
    logger.debug("Using local venv for deepstabp prediction")
    output_data = ToolInstance.dispatch(
        "deepstabp",
        {
            "operation": "predict",
            "sequences": inputs.sequences,
            "growth_temperature": config.growth_temperature,
            "measurement_condition": config.measurement_condition,
            "model_checkpoint": config.model_checkpoint,
            "batch_size": config.batch_size,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )

    tms = output_data["melting_temperatures"]
    if len(tms) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} DeepSTABp predictions, got {len(tms)}")

    return DeepSTABpPredictOutput(
        results=[DeepSTABpMetrics(melting_temperature=float(tm)) for tm in tms],
        metadata={
            "num_sequences": len(inputs.sequences),
            "growth_temperature": config.growth_temperature,
            "measurement_condition": config.measurement_condition,
            "model_checkpoint": config.model_checkpoint,
        },
    )
