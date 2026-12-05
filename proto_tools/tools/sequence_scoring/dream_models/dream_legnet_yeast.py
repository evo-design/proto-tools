"""LegNet yeast promoter expression from the 2022 Random Promoter DREAM Challenge (Penzar et al. 2023)."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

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
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

#: Constant 5' and 3' ends of every DREAM 2022 sequence around its 80 bp random region (pTpA library,
#: de Boer et al. 2020); ``train_sequences.txt`` and the test set list sequences as adapter-N80-adapter.
DREAM_YEAST_5P_ADAPTER = "TGCATTTTTTTCACATC"
DREAM_YEAST_3P_ADAPTER = "GGTTACGGCTGTT"
#: Length of the random promoter region in the DREAM 2022 library.
DREAM_YEAST_REGION_LENGTH = 80
#: Bundled checkpoint name: the autosome.org DREAM 2022 submission, ``models/dream2022/model_80.pth``.
DREAM_LEGNET_BUNDLED = "dream2022"
# LegNet reads a 150 bp window ending at the 3' adapter; the region plus 3' adapter must fit inside it.
_MAX_REGION_LENGTH = 150 - len(DREAM_YEAST_3P_ADAPTER)


class DreamLegNetYeastMetrics(Metrics):
    """Predicted expression of one yeast promoter.

    Metrics documented in ``metric_spec``:
        expression (float): Expected expression bin (0-17) under LegNet's predicted bin distribution.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "expression": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 17.0,
            "description": "Expected YFP expression bin (0-17) in chardonnay grape juice medium.",
            "better_values_are": "context-dependent",
        },
    }


class DreamLegNetYeastInput(BaseToolInput):
    """Input for LegNet yeast promoter scoring.

    Attributes:
        sequences (list[str]): Promoter DNA sequence(s): by default the 80 bp random region, which is
            placed in the DREAM library's plasmid context (``add_flanks``). A single string is normalized
            to a one-item list. Case is ignored; A, C, G, T and N are accepted, N encoding as 0.25 in
            every channel as upstream does.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Promoter DNA sequence(s), by default the 80 bp random region without flanks",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> list[Any]:
        """Normalize a single DNA sequence to a one-item list."""
        if value is None:
            raise ValueError("sequences cannot be None")
        if isinstance(value, str):
            return [value]
        if not value:
            raise ValueError("sequences cannot be empty")
        return value  # type: ignore[no-any-return]

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase each sequence and check its alphabet."""
        normalized = []
        for sequence in sequences:
            seq = sequence.upper().replace(" ", "").replace("\n", "")
            if not seq:
                raise ValueError("Sequence cannot be empty")
            invalid = set(seq) - set("ACGTN")
            if invalid:
                raise ValueError(f"Invalid nucleotide characters in sequence: {', '.join(sorted(invalid))}")
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


class DreamLegNetYeastResult(BaseModel):
    """Per-sequence LegNet prediction.

    Attributes:
        sequence (str): DNA sequence that was scored, as given.
        scores (DreamLegNetYeastMetrics): Predicted expression.
    """

    sequence: str = Field(title="Sequence", description="DNA sequence that was scored, as given")
    scores: DreamLegNetYeastMetrics = Field(title="Scores", description="Predicted expression bin (0-17)")


class DreamLegNetYeastOutput(BaseToolOutput):
    """Output from LegNet yeast promoter scoring.

    Attributes:
        results (list[DreamLegNetYeastResult]): Per-sequence predictions, in input order.
        model_checkpoint (str): Bundled checkpoint name or custom checkpoint path that was used.
    """

    results: list[DreamLegNetYeastResult] = Field(title="Results", description="Per-sequence predictions")
    model_checkpoint: str = Field(title="Model Checkpoint", description="Bundled checkpoint name or checkpoint path")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> DreamLegNetYeastResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[DreamLegNetYeastResult]:  # type: ignore[override]
        """Iterate over per-sequence results."""
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "csv"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            data = {
                "model_checkpoint": self.model_checkpoint,
                "results": [{"sequence": r.sequence, "scores": dict(r.scores.items())} for r in self.results],
            }
            path.write_text(json.dumps(data, indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sequence_index", "sequence", "expression"])
                for idx, result in enumerate(self.results):
                    writer.writerow([idx, result.sequence, result.scores["expression"]])
            return
        raise ValueError(f"Unsupported format: {file_format}")


class DreamLegNetYeastConfig(BaseConfig):
    """Configuration for LegNet yeast promoter scoring.

    Attributes:
        model_checkpoint (str): ``dream2022`` (the default) is the autosome.org DREAM 2022 submission,
            trained on all 6.7M training sequences. Anything else is a path to a ``.pth`` state dict of
            the same architecture; a local path runs only locally.
        add_flanks (bool): Treat each sequence as the random region and add the library's 5' and 3'
            adapters, as in training. Turn it off to score sequences already written adapter-region-adapter,
            the format of the DREAM data files.
        batch_size (int): Sequences per forward pass.
        device (str): Device used for inference.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run LegNet on",
        include_in_key=False,
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default=DREAM_LEGNET_BUNDLED,
        description="Bundled DREAM 2022 model ('dream2022') or a path to a LegNet .pth state dict.",
        examples=[DREAM_LEGNET_BUNDLED],
        reload_on_change=True,
    )
    add_flanks: bool = ConfigField(
        title="Add Flanks",
        default=True,
        description="Wrap each region in the DREAM library adapters; off for adapter-region-adapter input.",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=1024,
        ge=1,
        description="Sequences per forward pass; lower it if memory runs out",
        include_in_key=False,
    )

    @field_validator("model_checkpoint")
    @classmethod
    def _validate_checkpoint(cls, value: str) -> str:
        """Reject an empty checkpoint; the bundled name or a path passes through."""
        if not value:
            raise ValueError(f"model_checkpoint must not be empty; use '{DREAM_LEGNET_BUNDLED}' or a .pth path")
        return value

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local checkpoint file isn't present on a remote worker."""
        if self.model_checkpoint == DREAM_LEGNET_BUNDLED:
            return None
        return (
            f"model_checkpoint points to a local file not available on device='{device}'. Use the bundled "
            f"'{DREAM_LEGNET_BUNDLED}' model, or run locally with device='cuda' or device='cpu'."
        )


def _random_region(sequence: str, add_flanks: bool) -> str:
    """Return the random region of a sequence, checking the adapters when the input carries them."""
    if add_flanks:
        return sequence
    if not (sequence.startswith(DREAM_YEAST_5P_ADAPTER) and sequence.endswith(DREAM_YEAST_3P_ADAPTER)):
        raise ValueError(
            "With add_flanks=False each sequence must start with the DREAM 5' adapter "
            f"{DREAM_YEAST_5P_ADAPTER} and end with the 3' adapter {DREAM_YEAST_3P_ADAPTER}"
        )
    return sequence[len(DREAM_YEAST_5P_ADAPTER) : -len(DREAM_YEAST_3P_ADAPTER)]


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return DreamLegNetYeastInput(sequences=[_EXAMPLE_REGION])


# Random region of the first DREAM 2022 test sequence (filtered_test_data_with_MAUDE_expression.txt,
# Zenodo 10633252), measured MAUDE expression 0.156.
_EXAMPLE_REGION = "AAAAAAAAAAAAAAAAAAAAAAACTAGCAAACCAATGAAGCGGCTTGGCTTACAGGTACATTTTACCTTAGCGCTAAATG"


@tool(
    key="dream-legnet-yeast",
    label="LegNet Yeast Promoter Expression (DREAM 2022)",
    category="sequence_scoring",
    input_class=DreamLegNetYeastInput,
    config_class=DreamLegNetYeastConfig,
    output_class=DreamLegNetYeastOutput,
    metrics_class=DreamLegNetYeastMetrics,
    description="Predict yeast expression of 80 bp random promoter regions with the DREAM 2022 winning LegNet",
    uses_gpu=True,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=None,
    cacheable=True,
)
def run_dream_legnet_yeast(
    inputs: DreamLegNetYeastInput,
    config: DreamLegNetYeastConfig,
    instance: Any = None,
) -> DreamLegNetYeastOutput:
    """Predict yeast promoter expression with the DREAM 2022 LegNet.

    Each region is placed in the 150 bp plasmid window LegNet was trained on (upstream plasmid
    sequence, the region, then the 3' adapter), and the prediction is the average of the forward and
    reverse-complement strands, as upstream ``legnet/test.py`` predicts.

    Args:
        inputs (DreamLegNetYeastInput): Promoter sequences to score.
        config (DreamLegNetYeastConfig): Checkpoint, flank handling and runtime configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DreamLegNetYeastOutput: Predicted expression per sequence, in input order.
    """
    regions = [_random_region(sequence, config.add_flanks) for sequence in inputs.sequences]
    lengths = {len(region) for region in regions}
    if not min(lengths) or max(lengths) > _MAX_REGION_LENGTH:
        raise ValueError(f"LegNet scores random regions of 1-{_MAX_REGION_LENGTH} bp (80 bp in training)")
    if lengths != {DREAM_YEAST_REGION_LENGTH}:
        logger.warning(
            "LegNet was trained on %d bp random regions; other lengths score with reduced accuracy",
            DREAM_YEAST_REGION_LENGTH,
        )
    logger.debug("Dispatching LegNet yeast scoring to the dream_models worker")
    output_data = ToolInstance.dispatch(
        "dream_models",
        {
            "operation": "legnet_yeast",
            "regions": regions,
            "model_checkpoint": config.model_checkpoint,
            "batch_size": config.batch_size,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )
    expression: list[float] = output_data["expression"]
    if len(expression) != len(regions):
        raise ValueError(f"Expected {len(regions)} LegNet predictions, got {len(expression)}")
    return DreamLegNetYeastOutput(
        results=[
            DreamLegNetYeastResult(
                sequence=sequence, scores=DreamLegNetYeastMetrics.model_validate({"expression": float(value)})
            )
            for sequence, value in zip(inputs.sequences, expression, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
    )
