"""GRACE MPRA activity scoring of 30 bp composite TF elements in K562 and GM12878 (Fan et al. 2026)."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, Literal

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

GRACE_CELL_TYPES = ("K562", "GM12878")
GraceCellType = Literal["K562", "GM12878"]

#: Length of the variable element in the Fan et al. 2026 TF-motif MPRA library, the only length the
#: published GRACE models were trained and evaluated on.
GRACE_ELEMENT_LENGTH = 30
#: Bundled checkpoint name, which ``setup.sh`` downloads (Jingyu-Fan/GRACE, ``assets/models``).
GRACE_BUNDLED = "fan2026"


class GraceActivityMetrics(Metrics):
    """Predicted TF-motif MPRA activity for one 30 bp element.

    Metrics documented in ``metric_spec``:
        K562 (float): Predicted MPRA log2 fold change (RNA over plasmid DNA) in K562 cells.
        GM12878 (float): Predicted MPRA log2 fold change (RNA over plasmid DNA) in GM12878 cells.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "K562": {
            "availability": "when requested",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted MPRA log2 fold change (RNA over plasmid DNA) in K562 cells.",
            "better_values_are": "context-dependent",
        },
        "GM12878": {
            "availability": "when requested",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted MPRA log2 fold change (RNA over plasmid DNA) in GM12878 cells.",
            "better_values_are": "context-dependent",
        },
    }


class GraceScoreInput(BaseToolInput):
    """Input for GRACE scoring.

    Attributes:
        sequences (list[str]): 30 bp DNA element(s), without the MPRA adapters (the worker adds the
            library's flanks). A single string is normalized to a one-item list. Case is ignored; A, C,
            G, T and N are accepted, N encoding as an all-zero column as upstream does.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="30 bp DNA element(s) without MPRA adapters; A, C, G, T or N",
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
        """Uppercase each sequence and check its alphabet and its 30 bp length."""
        normalized = []
        for sequence in sequences:
            seq = sequence.upper().replace(" ", "").replace("\n", "")
            invalid = set(seq) - set("ACGTN")
            if invalid:
                raise ValueError(f"Invalid nucleotide characters in sequence: {', '.join(sorted(invalid))}")
            if len(seq) != GRACE_ELEMENT_LENGTH:
                raise ValueError(
                    f"GRACE scores {GRACE_ELEMENT_LENGTH} bp elements; got a sequence of length {len(seq)}"
                )
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


class GraceScoreResult(BaseModel):
    """Per-sequence GRACE prediction.

    Attributes:
        sequence (str): 30 bp element that was scored, as given (without the added flanks).
        scores (GraceActivityMetrics): Predicted log2 fold change keyed by requested cell type.
    """

    sequence: str = Field(title="Sequence", description="30 bp element that was scored, as given")
    scores: GraceActivityMetrics = Field(
        title="Activity Scores", description="Predicted MPRA log2 fold change keyed by cell type"
    )


class GraceScoreOutput(BaseToolOutput):
    """Output from GRACE scoring.

    Attributes:
        results (list[GraceScoreResult]): Per-sequence predictions, in input order.
        cell_types (list[str]): Cell types included in each result's ``scores``.
        model_checkpoint (str): Bundled checkpoint name or custom checkpoint directory that was used.
    """

    results: list[GraceScoreResult] = Field(title="Results", description="Per-sequence predictions")
    cell_types: list[str] = Field(title="Cell Types", description="Cell types included in each score dictionary")
    model_checkpoint: str = Field(
        title="Model Checkpoint", description="Bundled checkpoint name or custom checkpoint directory"
    )

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> GraceScoreResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[GraceScoreResult]:  # type: ignore[override]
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
        if file_format == "json":
            data = {
                "model_checkpoint": self.model_checkpoint,
                "cell_types": self.cell_types,
                "results": [{"sequence": r.sequence, "scores": dict(r.scores.items())} for r in self.results],
            }
            path.write_text(json.dumps(data, indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sequence_index", "sequence", *self.cell_types])
                for idx, result in enumerate(self.results):
                    writer.writerow([idx, result.sequence, *[result.scores[cell] for cell in self.cell_types]])
            return
        raise ValueError(f"Unsupported format: {file_format}")


class GraceScoreConfig(BaseConfig):
    """Configuration for GRACE scoring.

    Attributes:
        model_checkpoint (str): ``fan2026`` (the default) is the published release, one model per
            cell type (Jingyu-Fan/GRACE ``assets/models/GRACE_model.<cell>.ckpt``). Anything else is
            a path to a directory holding ``GRACE_model.<cell type>.ckpt`` files beside an
            ``activity_scaling.json`` that maps each cell type to the ``mean`` and ``std`` of the
            log2 fold changes its model was trained on; a local path runs only locally.
        cell_types (list[GraceCellType]): Cell types to predict; each has its own model.
        reverse_complement (bool): Average the prediction for each flanked element with that for its
            reverse complement, as upstream ``GracePredictor.predict_from_seqs`` does when asked to.
        batch_size (int): Sequences per forward pass.
        device (str): Device used for inference.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run GRACE on",
        include_in_key=False,
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default=GRACE_BUNDLED,
        description="Bundled release ('fan2026') or a directory of GRACE_model.<cell>.ckpt files.",
        examples=[GRACE_BUNDLED],
        reload_on_change=True,
    )
    cell_types: list[GraceCellType] = ConfigField(
        title="Cell Types",
        default=["K562", "GM12878"],
        min_length=1,
        description="Cell types to predict; each uses its own model.",
    )
    reverse_complement: bool = ConfigField(
        title="Average Reverse Complement",
        default=True,
        description="Average predictions for each flanked element and its reverse complement.",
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
            raise ValueError(f"model_checkpoint must not be empty; use '{GRACE_BUNDLED}' or a checkpoint directory")
        return value

    @field_validator("cell_types")
    @classmethod
    def _dedupe_cell_types(cls, value: list[str]) -> list[str]:
        """Drop repeated cell types, keeping the first occurrence's order."""
        return list(dict.fromkeys(value))

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local checkpoint directory isn't present on a remote worker."""
        if self.model_checkpoint == GRACE_BUNDLED:
            return None
        return (
            f"model_checkpoint points to a local directory not available on device='{device}'. Use the "
            f"bundled '{GRACE_BUNDLED}' models, or run locally with device='cuda' or device='cpu'."
        )


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return GraceScoreInput(sequences=[_EXAMPLE_ELEMENT])


# A held-out (subset "test" in both cells) composite element of the Fan et al. 2026 TF-motif MPRA
# library (GRACE assets/data tables): the original 30-mer of Gabpa:Elk1:Elk3.W.Hivep2_-4|+|+, measured
# log2 fold change 1.54 in K562 and 0.86 in GM12878.
_EXAMPLE_ELEMENT = "CGGGGACTCGGTAACCGGAAGTCATCCGAA"


@tool(
    key="grace-score",
    label="GRACE Composite Element MPRA Activity",
    category="sequence_scoring",
    input_class=GraceScoreInput,
    config_class=GraceScoreConfig,
    output_class=GraceScoreOutput,
    metrics_class=GraceActivityMetrics,
    description="Predict MPRA activity of 30 bp composite TF-motif elements in K562 and GM12878 cells",
    uses_gpu=True,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=None,
    cacheable=True,
)
def run_grace_score(
    inputs: GraceScoreInput,
    config: GraceScoreConfig,
    instance: Any = None,
) -> GraceScoreOutput:
    """Predict MPRA log2 fold change of 30 bp elements with GRACE.

    Each element is placed between the library's adapter flanks (10 bp each side, 50 bp in total) and
    scored by the cell type's model; the prediction is mapped from the model's standardized scale back
    to log2 fold change with the mean and standard deviation of that cell type's training table.

    Args:
        inputs (GraceScoreInput): 30 bp elements to score.
        config (GraceScoreConfig): Checkpoint, cell type and runtime configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        GraceScoreOutput: Predicted activity per sequence and cell type, in input order.
    """
    logger.debug("Dispatching GRACE scoring to the grace worker")
    output_data = ToolInstance.dispatch(
        "grace",
        {
            "operation": "score",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "cell_types": list(config.cell_types),
            "reverse_complement": config.reverse_complement,
            "batch_size": config.batch_size,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )
    activity: dict[str, list[float]] = output_data["activity"]
    for cell in config.cell_types:
        if len(activity[cell]) != len(inputs.sequences):
            raise ValueError(f"Expected {len(inputs.sequences)} {cell} predictions, got {len(activity[cell])}")
    return GraceScoreOutput(
        results=[
            GraceScoreResult(
                sequence=sequence,
                scores=GraceActivityMetrics.model_validate(
                    {cell: float(activity[cell][i]) for cell in config.cell_types}
                ),
            )
            for i, sequence in enumerate(inputs.sequences)
        ],
        cell_types=list(config.cell_types),
        model_checkpoint=config.model_checkpoint,
    )
