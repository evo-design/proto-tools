"""BPNet transcription factor ChIP-seq scoring of DNA sequences with ENCODE models."""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field

from proto_tools.tools.sequence_scoring.chrombpnet.catalog import CHROMBPNET_COLLECTIONS
from proto_tools.tools.sequence_scoring.chrombpnet.chrombpnet_accessibility import export_scores
from proto_tools.tools.sequence_scoring.chrombpnet.shared_data_models import (
    ChromBPNetModelConfig,
    ChromBPNetModelInfo,
    ChromBPNetScoreMetrics,
    ChromBPNetSequenceInput,
    ChromBPNetSequenceResult,
    checkpoint_specs,
    finish_model_info,
    prepare_windows,
    score_metrics,
    worker_payload,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseToolOutput, ConfigField, ToolInstance

logger = logging.getLogger(__name__)

# Input:
ChromBPNetBPNetInput = ChromBPNetSequenceInput


class ChromBPNetBPNetConfig(ChromBPNetModelConfig):
    """Configuration for BPNet TF ChIP-seq scoring.

    Attributes:
        model_checkpoint (str): An ENCODE BPNet model from the bundled catalog, by repository name
            (``encode-bpnet-CTCF-ChIP-seq-K562-ENCSR000EGM-ENCSR957ZSR``) or ENCODE experiment or
            annotation accession, or a local model directory or ``.h5`` file.
        folds (list[ChromBPNetFold]): Cross-validation folds to run and average.
        padding (ChromBPNetPadding): How a sequence shorter than 2,114 bp fills the window.
        return_profile (bool): Also return the fold-averaged stranded profile probabilities.
        batch_size (int): Sequences per forward pass.
        device (str): Device used for inference.
    """

    COLLECTION: ClassVar[str] = "bpnet"

    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default=CHROMBPNET_COLLECTIONS["bpnet"].default_model,
        description="Catalog BPNet model name or ENCODE accession, or a local model directory or .h5 file.",
    )


class ChromBPNetBPNetResult(ChromBPNetSequenceResult):
    """BPNet predictions for one input sequence.

    Attributes:
        profile (list[list[float]] | None): Fold-averaged probability of a read at each of the
            1,000 output bases, as ``[plus_strand, minus_strand]``; the two strands share one
            distribution, so all 2,000 values sum to 1. Only when ``return_profile`` is set.
    """

    profile: list[list[float]] | None = Field(
        default=None,
        title="Profile",
        description="Fold-averaged [plus, minus] strand profile probabilities (jointly sum to 1), if requested",
    )


class ChromBPNetBPNetOutput(BaseToolOutput):
    """Output from BPNet TF ChIP-seq scoring.

    Attributes:
        results (list[ChromBPNetBPNetResult]): Per-sequence predictions, in input order.
        model (ChromBPNetModelInfo): Provenance of the model run.
        padding (str): Padding policy applied to sequences shorter than 2,114 bp.
    """

    results: list[ChromBPNetBPNetResult] = Field(title="Results", description="Per-sequence predictions")
    model: ChromBPNetModelInfo = Field(title="Model", description="Provenance of the model run")
    padding: str = Field(title="Padding", description="Padding policy applied to short sequences")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> ChromBPNetBPNetResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[ChromBPNetBPNetResult]:  # type: ignore[override]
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
        export_scores(self, export_path, file_format)


def example_input() -> Any:
    """Minimal valid input for testing and examples: one 2,114 bp window."""
    return ChromBPNetBPNetInput(sequences=["ACGT" * 528 + "AC"])


@tool(
    key="chrombpnet-bpnet",
    label="BPNet TF ChIP-seq",
    category="sequence_scoring",
    input_class=ChromBPNetBPNetInput,
    config_class=ChromBPNetBPNetConfig,
    output_class=ChromBPNetBPNetOutput,
    metrics_class=ChromBPNetScoreMetrics,
    description="Predict transcription factor ChIP-seq counts for DNA sequences with ENCODE BPNet models",
    uses_gpu=True,
    pin_visible_devices=True,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=1024,
    cacheable=True,
)
def run_chrombpnet_bpnet(
    inputs: ChromBPNetBPNetInput,
    config: ChromBPNetBPNetConfig,
    instance: Any = None,
) -> ChromBPNetBPNetOutput:
    """Score DNA sequences with a fold-averaged ENCODE BPNet model and an all-zero control.

    Args:
        inputs (ChromBPNetBPNetInput): DNA sequences of at most 2,114 bp.
        config (ChromBPNetBPNetConfig): Model, folds, padding and runtime settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        ChromBPNetBPNetOutput: Per-sequence log counts, counts and core counts, with the stranded
            profile when requested.
    """
    windows, cores = prepare_windows(inputs.sequences, config.padding)
    specs, info = checkpoint_specs(config, "bpnet")

    logger.debug("Using local venv for BPNet scoring")
    result = ToolInstance.dispatch(
        "chrombpnet",
        worker_payload("bpnet", config, windows, cores, specs),
        instance=instance,
        config=config,
    )
    info = finish_model_info(info, result["applied"])
    rows = result["scores"]
    if len(rows) != len(windows):
        raise ValueError(f"Expected {len(windows)} BPNet score rows, got {len(rows)}")

    results = [
        ChromBPNetBPNetResult(
            sequence=sequence,
            sequence_length=len(sequence),
            core_start=core[0],
            core_end=core[1],
            scores=score_metrics(row),
            profile=row["profile"] if config.return_profile else None,
        )
        for sequence, core, row in zip(inputs.sequences, cores, rows, strict=True)
    ]
    return ChromBPNetBPNetOutput(results=results, model=info, padding=config.padding)
