"""DeepSTARR developmental and housekeeping enhancer activity in Drosophila S2 cells."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from proto_tools.tools.sequence_scoring.deepstarr.shared_data_models import (
    DeepSTARRSequencesInput,
    check_sequence_lengths,
    local_checkpoint_on_remote,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolOutput, ConfigField, ToolInstance
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# Bundled model names, downloaded by setup.sh; any other model_checkpoint is a path to your own model.
DEEPSTARR_BUNDLED_MODELS: frozenset[str] = frozenset({"deepstarr"})
DEEPSTARR_SEQ_LENGTH = 249


class DeepSTARRActivityMetrics(Metrics):
    """DeepSTARR enhancer activity predictions for one sequence.

    Metrics documented in ``metric_spec``:
        Dev (float): Predicted developmental enhancer activity (log2 STARR-seq enrichment).
        Hk (float): Predicted housekeeping enhancer activity (log2 STARR-seq enrichment).
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "Dev": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted developmental enhancer activity in S2 cells (log2 UMI-STARR-seq enrichment).",
            "better_values_are": "context-dependent",
        },
        "Hk": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted housekeeping enhancer activity in S2 cells (log2 UMI-STARR-seq enrichment).",
            "better_values_are": "context-dependent",
        },
    }


# Input:
DeepSTARRScoreInput = DeepSTARRSequencesInput


class DeepSTARRScoreConfig(BaseConfig):
    """Configuration for DeepSTARR scoring.

    Attributes:
        model_checkpoint (str): ``"deepstarr"`` (the published model, downloaded by setup.sh) or
            the path prefix of your own Keras model saved as ``<prefix>.json`` + ``<prefix>.h5``
            with DeepSTARR's two outputs (developmental, housekeeping), as upstream's ``-m`` flag takes.
        batch_size (int): Sequences per forward pass; does not change the predictions.
    """

    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="deepstarr",
        description="Bundled model name ('deepstarr') or the path prefix of a Keras <prefix>.json/.h5 pair.",
        reload_on_change=True,
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=32,
        ge=1,
        description="Sequences per forward pass (Keras predict default); does not change predictions.",
        include_in_key=False,
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local model path isn't present on a remote worker."""
        return local_checkpoint_on_remote(self.model_checkpoint, DEEPSTARR_BUNDLED_MODELS, device)


class DeepSTARRScoreResult(BaseModel):
    """DeepSTARR predictions for one sequence.

    Attributes:
        sequence (str): DNA sequence that was scored.
        scores (DeepSTARRActivityMetrics): Developmental (``Dev``) and housekeeping (``Hk``) activity.
    """

    sequence: str = Field(title="Sequence", description="DNA sequence scored by DeepSTARR")
    scores: DeepSTARRActivityMetrics = Field(
        title="Activity Scores", description="Predicted Dev and Hk log2 enhancer activity"
    )


class DeepSTARRScoreOutput(BaseToolOutput):
    """Output from DeepSTARR scoring.

    Attributes:
        results (list[DeepSTARRScoreResult]): Per-sequence predictions, in input order.
        model_checkpoint (str): Model the predictions came from.
    """

    results: list[DeepSTARRScoreResult] = Field(title="Results", description="Per-sequence DeepSTARR predictions")
    model_checkpoint: str = Field(title="Model / Checkpoint", description="Model the predictions came from")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> DeepSTARRScoreResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[DeepSTARRScoreResult]:  # type: ignore[override]
        """Iterate over per-sequence results."""
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "json"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        path = Path(export_path).with_suffix(f".{file_format}")
        rows = [{"sequence": r.sequence, "Dev": r.scores["Dev"], "Hk": r.scores["Hk"]} for r in self.results]
        if file_format == "json":
            path.write_text(json.dumps({"results": rows, "model_checkpoint": self.model_checkpoint}, indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sequence_index", "sequence", "Dev", "Hk"])
                writer.writeheader()
                for index, row in enumerate(rows):
                    writer.writerow({"sequence_index": index, **row})
            return
        raise ValueError(f"Unsupported format: {file_format}")


def example_input() -> DeepSTARRScoreInput:
    """Return the first sequence of upstream's ``Sequences_example.fa`` (a developmental enhancer)."""
    return DeepSTARRScoreInput(
        sequences=[
            "TTGACTAAAAAATATTCAAAATATAAACCAAACCAAACAACAAGCTCTTTGTTTTTGTTTACTCTAGGCGAAACAGAACTTTGAACTGCGTATG"
            "ATAAATAGTTAATCACGCCACTTCTCTAGCATCACGCCACTTTTTTATGACGCAATTTCTGCGTAGATGATGGGACAGTTTTAGGTGTAAGCAT"
            "ATGAGTCATTTTGTTTTTATTAACCAAATATATATATATTACAAAAAGTGAGTTGAACTGA"
        ]
    )


@tool(
    key="deepstarr-score",
    label="DeepSTARR Enhancer Activity",
    category="sequence_scoring",
    input_class=DeepSTARRScoreInput,
    config_class=DeepSTARRScoreConfig,
    output_class=DeepSTARRScoreOutput,
    metrics_class=DeepSTARRActivityMetrics,
    description="Predict developmental and housekeeping enhancer activity of 249 bp Drosophila S2 sequences",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=10000,
    cacheable=True,
)
def run_deepstarr_score(
    inputs: DeepSTARRScoreInput,
    config: DeepSTARRScoreConfig,
    instance: Any = None,
) -> DeepSTARRScoreOutput:
    """Predict S2-cell developmental and housekeeping enhancer activity with DeepSTARR.

    Args:
        inputs (DeepSTARRScoreInput): DNA sequences, 249 bp for the bundled model.
        config (DeepSTARRScoreConfig): Model checkpoint and batch size.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepSTARRScoreOutput: Per-sequence ``Dev`` and ``Hk`` predictions, in input order.

    Examples:
        >>> out = run_deepstarr_score(DeepSTARRScoreInput(sequences=["ACGT" * 62 + "A"]))
        >>> out.results[0].scores["Dev"]  # doctest: +SKIP
    """
    if config.model_checkpoint in DEEPSTARR_BUNDLED_MODELS:
        check_sequence_lengths(inputs.sequences, DEEPSTARR_SEQ_LENGTH, "DeepSTARR")
    logger.debug("Using local venv for deepstarr score")
    payload = ToolInstance.dispatch(
        "deepstarr",
        {
            "operation": "score_s2",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "batch_size": config.batch_size,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    rows = payload["scores"]
    if len(rows) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} DeepSTARR score rows, got {len(rows)}")
    return DeepSTARRScoreOutput(
        results=[
            DeepSTARRScoreResult(
                sequence=sequence,
                scores=DeepSTARRActivityMetrics(Dev=float(row["Dev"]), Hk=float(row["Hk"])),
            )
            for sequence, row in zip(inputs.sequences, rows, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
    )
