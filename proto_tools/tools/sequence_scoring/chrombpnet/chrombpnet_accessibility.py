"""ChromBPNet chromatin accessibility (ATAC-seq / DNase-seq) scoring of DNA sequences."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import Field

from proto_tools.tools.sequence_scoring.chrombpnet.catalog import ChromBPNetVariant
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
ChromBPNetAccessibilityInput = ChromBPNetSequenceInput


class ChromBPNetAccessibilityConfig(ChromBPNetModelConfig):
    """Configuration for ChromBPNet accessibility scoring.

    Attributes:
        model_checkpoint (str): An ENCODE ChromBPNet model from the bundled catalog, by repository
            name (``encode-chrombpnet-DNASE-K562-ENCSR000EOT-ENCSR296UHQ``) or ENCODE experiment or
            annotation accession, or a local model directory or ``.h5`` file.
        model_variant (ChromBPNetVariant): Which of the three per-fold models to run.
        folds (list[ChromBPNetFold]): Cross-validation folds to run and average.
        padding (ChromBPNetPadding): How a sequence shorter than 2,114 bp fills the window.
        return_profile (bool): Also return the fold-averaged 1,000 bp profile probabilities.
        batch_size (int): Sequences per forward pass.
        device (str): Device used for inference.
    """

    COLLECTION: ClassVar[str] = "chrombpnet"

    model_variant: ChromBPNetVariant = ConfigField(
        title="Model Variant",
        default="chrombpnet_nobias",
        description="chrombpnet_nobias (bias-corrected), chrombpnet (with Tn5/DNase bias) or bias_scaled.",
    )


class ChromBPNetAccessibilityResult(ChromBPNetSequenceResult):
    """ChromBPNet predictions for one input sequence.

    Attributes:
        profile (list[float] | None): Fold-averaged probability of each of the 1,000 output
            bases, summing to 1; only when ``return_profile`` is set.
    """

    profile: list[float] | None = Field(
        default=None, title="Profile", description="Fold-averaged 1,000 bp profile probabilities, if requested"
    )


class ChromBPNetAccessibilityOutput(BaseToolOutput):
    """Output from ChromBPNet accessibility scoring.

    Attributes:
        results (list[ChromBPNetAccessibilityResult]): Per-sequence predictions, in input order.
        model (ChromBPNetModelInfo): Provenance of the model run.
        padding (str): Padding policy applied to sequences shorter than 2,114 bp.
    """

    results: list[ChromBPNetAccessibilityResult] = Field(title="Results", description="Per-sequence predictions")
    model: ChromBPNetModelInfo = Field(title="Model", description="Provenance of the model run")
    padding: str = Field(title="Padding", description="Padding policy applied to short sequences")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> ChromBPNetAccessibilityResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[ChromBPNetAccessibilityResult]:  # type: ignore[override]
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


def export_scores(output: Any, export_path: Path | str, file_format: str) -> None:
    """Write a ChromBPNet or BPNet output as JSON (everything) or CSV (one row per sequence)."""
    path = Path(export_path).with_suffix(f".{file_format}")
    if file_format == "json":
        with open(path, "w") as f:
            json.dump(output.model_dump(include={"results", "model", "padding"}), f, indent=2)
        return
    if file_format == "csv":
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["sequence_index", "sequence_length", "log_counts", "counts", "core_counts", "fold_log_counts"]
            )
            for idx, result in enumerate(output.results):
                scores = result.scores
                writer.writerow(
                    [
                        idx,
                        result.sequence_length,
                        scores["log_counts"],
                        scores["counts"],
                        scores["core_counts"],
                        json.dumps(scores.fold_log_counts),
                    ]
                )
        return
    raise ValueError(f"Unsupported format: {file_format}")


def example_input() -> Any:
    """Minimal valid input for testing and examples: one 2,114 bp window."""
    return ChromBPNetAccessibilityInput(sequences=["ACGT" * 528 + "AC"])


@tool(
    key="chrombpnet-accessibility",
    label="ChromBPNet Accessibility",
    category="sequence_scoring",
    input_class=ChromBPNetAccessibilityInput,
    config_class=ChromBPNetAccessibilityConfig,
    output_class=ChromBPNetAccessibilityOutput,
    metrics_class=ChromBPNetScoreMetrics,
    description="Predict bias-corrected ATAC-seq or DNase-seq counts for DNA sequences with ENCODE ChromBPNet models",
    uses_gpu=True,
    pin_visible_devices=True,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=1024,
    cacheable=True,
)
def run_chrombpnet_accessibility(
    inputs: ChromBPNetAccessibilityInput,
    config: ChromBPNetAccessibilityConfig,
    instance: Any = None,
) -> ChromBPNetAccessibilityOutput:
    """Score DNA sequences with a fold-averaged ENCODE ChromBPNet model.

    Args:
        inputs (ChromBPNetAccessibilityInput): DNA sequences of at most 2,114 bp.
        config (ChromBPNetAccessibilityConfig): Model, variant, folds, padding and runtime settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        ChromBPNetAccessibilityOutput: Per-sequence log counts, counts and core counts, with the
            profile when requested.
    """
    windows, cores = prepare_windows(inputs.sequences, config.padding)
    specs, info = checkpoint_specs(config, config.model_variant)

    logger.debug("Using local venv for ChromBPNet accessibility scoring")
    result = ToolInstance.dispatch(
        "chrombpnet",
        worker_payload("accessibility", config, windows, cores, specs),
        instance=instance,
        config=config,
    )
    info = finish_model_info(info, result["applied"])
    rows = result["scores"]
    if len(rows) != len(windows):
        raise ValueError(f"Expected {len(windows)} ChromBPNet score rows, got {len(rows)}")

    results = [
        ChromBPNetAccessibilityResult(
            sequence=sequence,
            sequence_length=len(sequence),
            core_start=core[0],
            core_end=core[1],
            scores=score_metrics(row),
            profile=row["profile"][0] if config.return_profile else None,
        )
        for sequence, core, row in zip(inputs.sequences, cores, rows, strict=True)
    ]
    return ChromBPNetAccessibilityOutput(results=results, model=info, padding=config.padding)
