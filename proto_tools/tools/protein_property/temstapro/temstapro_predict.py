"""TemStaPro protein thermostability prediction."""

import csv
import json
import logging
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    InputField,
    ToolInstance,
)
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# Residue letters the ProtT5 tokenizer accepts. Upstream maps U, Z and O to X before
# embedding, so they are accepted here and mapped by the worker the same way.
TEMSTAPRO_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO")

# Classifier temperature thresholds (degrees Celsius), in upstream order.
DEFAULT_THRESHOLDS = [40, 45, 50, 55, 60, 65]
MORE_THRESHOLDS = [40, 45, 50, 55, 60, 65, 70, 75, 80]


def thresholds_for(more_thresholds: bool) -> list[int]:
    """Return the classifier thresholds used for the given ``more_thresholds`` setting.

    Args:
        more_thresholds (bool): Whether the extended 40-80 C range is enabled.

    Returns:
        list[int]: Temperature thresholds in degrees Celsius, ascending.
    """
    return MORE_THRESHOLDS if more_thresholds else DEFAULT_THRESHOLDS


# ============================================================================
# Data Models
# ============================================================================


class TemStaProPredictInput(BaseToolInput):
    """Input for TemStaPro thermostability prediction.

    Attributes:
        sequences (list[str]): Protein sequences in one-letter code. A single string is
            normalized to a one-element list. Lowercase letters, gaps and whitespace are
            rejected rather than cleaned, so the scored sequence is the one supplied.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences (one-letter code) to classify for thermostability.",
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
        """Require a non-empty list of non-empty sequences over the ProtT5 alphabet."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            invalid = sorted(set(sequence) - TEMSTAPRO_ALPHABET)
            if invalid:
                position = next(i for i, aa in enumerate(sequence, start=1) if aa in invalid)
                raise ValueError(
                    f"sequences[{index}]: invalid character(s) {invalid} starting at position {position}. "
                    f"Use uppercase one-letter amino acid codes ({''.join(sorted(TEMSTAPRO_ALPHABET))})."
                )
        return sequences


class TemStaProPredictConfig(BaseConfig):
    """Configuration for TemStaPro thermostability prediction.

    Attributes:
        more_thresholds (bool): Add the 70, 75 and 80 C classifiers and a
            thermophilicity label (upstream ``--more-thresholds``). Off by default,
            matching the upstream default 40-65 C range.
        device (str): Device for the ProtT5-XL encoder and the classifiers.
    """

    more_thresholds: bool = ConfigField(
        title="More Thresholds",
        default=False,
        description="Add the 70/75/80 C classifiers and a thermophilicity label (--more-thresholds)",
    )
    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run the ProtT5-XL encoder and classifiers on",
        include_in_key=False,
    )


class TemStaProPrediction(Metrics):
    """TemStaPro prediction for one protein.

    Each ``prob_t{T}`` metric is the mean, over five independently trained classifiers,
    of the predicted probability that the protein comes from an organism whose growth
    temperature is at or above ``T`` degrees Celsius.

    Metrics documented in ``metric_spec``:
        prob_t40 ... prob_t65 (float): Always present. Range ``[0, 1]``.
        prob_t70, prob_t75, prob_t80 (float): Present only with ``more_thresholds=True``.

    Attributes:
        left_hand_label (str): Temperature range just below the first threshold whose
            probability falls under 0.5, scanning upward (upstream ``left_hand_label``).
        right_hand_label (str): Temperature range just above the last threshold whose
            probability is at least 0.5, scanning downward (upstream ``right_hand_label``).
        clash (bool): Whether the thresholded predictions are not monotonic, i.e. a higher
            threshold is predicted positive while a lower one is not (upstream ``clash``).
        thermophilicity (str | None): ``mesophilic``, ``thermophilic``,
            ``hyperthermophilic`` or ``undetermined``. Only set with ``more_thresholds=True``.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        **{
            f"prob_t{t}": {
                "description": f"Mean ensemble probability that the growth temperature is >= {t} C.",
                "availability": "always",
                "type": "float",
                "min": 0.0,
                "max": 1.0,
                "unit": None,
                "better_values_are": "context-dependent",
            }
            for t in DEFAULT_THRESHOLDS
        },
        **{
            f"prob_t{t}": {
                "description": f"Mean ensemble probability that the growth temperature is >= {t} C.",
                "availability": "more_thresholds=True only",
                "type": "float",
                "min": 0.0,
                "max": 1.0,
                "unit": None,
                "better_values_are": "context-dependent",
            }
            for t in MORE_THRESHOLDS[len(DEFAULT_THRESHOLDS) :]
        },
    }
    primary_metric: str | None = Field(
        default="prob_t65",
        title="Primary Metric",
        description="Headline metric: probability of thermostability at the 65 C threshold.",
    )

    left_hand_label: str = Field(
        title="Left-hand Label",
        description="Range below the first threshold predicted negative, scanning upward.",
    )
    right_hand_label: str = Field(
        title="Right-hand Label",
        description="Range above the last threshold predicted positive, scanning downward.",
    )
    clash: bool = Field(
        title="Clash",
        description="True when thresholded predictions are not monotonic across thresholds.",
    )
    thermophilicity: str | None = Field(
        default=None,
        title="Thermophilicity",
        description="Thermophilicity class; only set when more_thresholds=True.",
    )


class TemStaProPredictOutput(BaseToolOutput):
    """Output from TemStaPro thermostability prediction.

    Attributes:
        predictions (list[TemStaProPrediction]): One prediction per input sequence,
            index-aligned with ``inputs.sequences``.
        thresholds (list[int]): Classifier thresholds (degrees Celsius) that were run.
    """

    predictions: list[TemStaProPrediction] = Field(
        title="Predictions",
        description="One prediction per input sequence, index-aligned with the inputs.",
    )
    thresholds: list[int] = Field(
        title="Thresholds",
        description="Classifier temperature thresholds (degrees Celsius) that were run.",
    )

    def __len__(self) -> int:
        """Number of sequences predicted."""
        return len(self.predictions)

    def __getitem__(self, index: int) -> TemStaProPrediction:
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
        """Write one row per sequence to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        rows = [
            {
                **dict(prediction.items()),
                "left_hand_label": prediction.left_hand_label,
                "right_hand_label": prediction.right_hand_label,
                "clash": prediction.clash,
                "thermophilicity": prediction.thermophilicity,
            }
            for prediction in self.predictions
        ]
        if file_format == "json":
            path.write_text(json.dumps(rows, indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")
        columns = [f"prob_t{t}" for t in self.thresholds] + [
            "left_hand_label",
            "right_hand_label",
            "clash",
            "thermophilicity",
        ]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


# ============================================================================
# Tool Implementation
# ============================================================================


def example_input() -> TemStaProPredictInput:
    """Minimal valid input for testing and examples."""
    return TemStaProPredictInput(
        sequences=[
            # Short sequence from the upstream test set (tests/data/multiple_short_sequences.fasta)
            "MTVKSIKVKLRLDNMPEIRAGLWKLHTEVNAGVRYYTEWLSLLRQEN",
            # Hen egg-white lysozyme (UniProt P00698), mature chain
            "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
        ]
    )


@tool(
    key="temstapro-predict",
    label="TemStaPro Thermostability",
    category="protein_property",
    input_class=TemStaProPredictInput,
    config_class=TemStaProPredictConfig,
    output_class=TemStaProPredictOutput,
    description="Predict protein thermostability at 40-65 (or 40-80) C thresholds with TemStaPro",
    metrics_class=TemStaProPrediction,
    example_input=example_input,
    uses_gpu=True,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    max_chunk_size=256,
)
def run_temstapro_predict(
    inputs: TemStaProPredictInput,
    config: TemStaProPredictConfig,
    instance: Any = None,
) -> TemStaProPredictOutput:
    """Predict protein thermostability with TemStaPro.

    Each sequence is embedded with ProtT5-XL (mean over residues) and scored by five
    classifiers per temperature threshold. The five probabilities are averaged, and the
    averaged probabilities give the temperature-range labels and the clash flag exactly
    as upstream's mean-embedding mode does.

    Args:
        inputs (TemStaProPredictInput): Protein sequences to classify.
        config (TemStaProPredictConfig): Threshold range and device.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        TemStaProPredictOutput: One prediction per input sequence, index-aligned with
            ``inputs.sequences``.

    Example:
        >>> out = run_temstapro_predict(TemStaProPredictInput(sequences=["MTVKSIKVKLRLDNMPEIR"]))
        >>> 0.0 <= out.predictions[0].prob_t40 <= 1.0
        True
    """
    logger.debug("Using local venv for temstapro prediction")
    thresholds = thresholds_for(config.more_thresholds)
    output_data = ToolInstance.dispatch(
        "temstapro",
        {
            "operation": "predict",
            "sequences": inputs.sequences,
            "thresholds": thresholds,
            "more_thresholds": config.more_thresholds,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )

    predictions = []
    for record in output_data["predictions"]:
        # Probabilities land in the Metrics extras, so they are passed as untyped kwargs.
        probabilities: dict[str, Any] = {
            f"prob_t{t}": float(p) for t, p in zip(thresholds, record["probabilities"], strict=True)
        }
        predictions.append(
            TemStaProPrediction(
                **probabilities,
                left_hand_label=record["left_hand_label"],
                right_hand_label=record["right_hand_label"],
                clash=record["clash"],
                thermophilicity=record["thermophilicity"],
            )
        )
    if len(predictions) != len(inputs.sequences):
        raise ValueError(f"temstapro returned {len(predictions)} predictions for {len(inputs.sequences)} sequences")

    return TemStaProPredictOutput(
        predictions=predictions,
        thresholds=thresholds,
        metadata={
            "num_sequences": len(inputs.sequences),
            "more_thresholds": config.more_thresholds,
            "thresholds": thresholds,
        },
    )
