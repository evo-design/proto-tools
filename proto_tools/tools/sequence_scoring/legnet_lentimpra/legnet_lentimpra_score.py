"""MPRA-LegNet lentiMPRA activity scoring for HepG2, K562 and WTC11 (Agarwal et al. 2025)."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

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

LEGNET_LENTIMPRA_CELL_TYPES = ("HepG2", "K562", "WTC11")
LegNetLentiMPRACellType = Literal["HepG2", "K562", "WTC11"]

#: The lentiMPRA reporter adapters around every 200 bp element in the Agarwal et al. 2025 library
#: (15 nt 5' and 15 nt 3', Supplementary Table 3); every training sequence is adapter-element-adapter.
LEGNET_LENTIMPRA_5P_ADAPTER = "AGGACCGGATCAACT"
LEGNET_LENTIMPRA_3P_ADAPTER = "CATTGCGTGAACCGA"
#: Element length of the library, and the 230 bp the models were trained on with both adapters.
LEGNET_LENTIMPRA_ELEMENT_LENGTH = 200
LEGNET_LENTIMPRA_MODEL_LENGTH = 230
#: Ten cross-validation folds; each cell type has 90 checkpoints, one per (test fold, validation fold).
LEGNET_LENTIMPRA_NUM_FOLDS = 10
#: Bundled checkpoint name, which ``setup.sh`` downloads (Zenodo 10558183, ``final_dump.zip``).
LEGNET_LENTIMPRA_BUNDLED = "agarwal2025"
# Four max-pool halvings in the published architecture; a shorter input pools to nothing.
_MIN_MODEL_LENGTH = 16


class LegNetLentiMPRAActivityMetrics(Metrics):
    """Predicted lentiMPRA activity for one sequence.

    Metrics documented in ``metric_spec``:
        HepG2 (float): Predicted log2(RNA/DNA) lentiMPRA activity in HepG2 cells.
        K562 (float): Predicted log2(RNA/DNA) lentiMPRA activity in K562 cells.
        WTC11 (float): Predicted log2(RNA/DNA) lentiMPRA activity in WTC11 iPS cells.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "HepG2": {
            "availability": "when requested",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted log2(RNA/DNA) lentiMPRA activity in HepG2 cells.",
            "better_values_are": "context-dependent",
        },
        "K562": {
            "availability": "when requested",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted log2(RNA/DNA) lentiMPRA activity in K562 cells.",
            "better_values_are": "context-dependent",
        },
        "WTC11": {
            "availability": "when requested",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted log2(RNA/DNA) lentiMPRA activity in WTC11 iPS cells.",
            "better_values_are": "context-dependent",
        },
    }


class LegNetLentiMPRAScoreInput(BaseToolInput):
    """Input for MPRA-LegNet lentiMPRA scoring.

    Attributes:
        sequences (list[str]): Regulatory element DNA sequence(s), normally the 200 bp element
            without the reporter adapters (``add_adapters`` adds them). A single string is normalized
            to a one-item list. Case is ignored; A, C, G, T and N are accepted, N encoding as 0.25
            in every channel as upstream does.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Regulatory element DNA sequence(s), normally 200 bp without reporter adapters",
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


class LegNetLentiMPRAScoreResult(BaseModel):
    """Per-sequence MPRA-LegNet prediction.

    Attributes:
        sequence (str): DNA sequence that was scored, as given (without added adapters).
        scores (LegNetLentiMPRAActivityMetrics): Predicted activity keyed by requested cell type.
    """

    sequence: str = Field(title="Sequence", description="DNA sequence that was scored, as given")
    scores: LegNetLentiMPRAActivityMetrics = Field(
        title="Activity Scores", description="Predicted log2(RNA/DNA) activity keyed by cell type"
    )


class LegNetLentiMPRAScoreOutput(BaseToolOutput):
    """Output from MPRA-LegNet lentiMPRA scoring.

    Attributes:
        results (list[LegNetLentiMPRAScoreResult]): Per-sequence predictions, in input order.
        cell_types (list[str]): Cell types included in each result's ``scores``.
        model_checkpoint (str): Bundled checkpoint name or custom checkpoint directory that was used.
        test_fold (int | None): Held-out fold whose nine models were averaged, or ``None`` for all.
        num_models (int): Checkpoints averaged per cell type.
    """

    results: list[LegNetLentiMPRAScoreResult] = Field(title="Results", description="Per-sequence predictions")
    cell_types: list[str] = Field(title="Cell Types", description="Cell types included in each score dictionary")
    model_checkpoint: str = Field(
        title="Model Checkpoint", description="Bundled checkpoint name or custom checkpoint directory"
    )
    test_fold: int | None = Field(
        default=None, title="Test Fold", description="Held-out fold whose models were averaged (None = all)"
    )
    num_models: int = Field(title="Models Averaged", description="Checkpoints averaged per cell type")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> LegNetLentiMPRAScoreResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[LegNetLentiMPRAScoreResult]:  # type: ignore[override]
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
                "test_fold": self.test_fold,
                "num_models": self.num_models,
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


class LegNetLentiMPRAScoreConfig(BaseConfig):
    """Configuration for MPRA-LegNet lentiMPRA scoring.

    Attributes:
        model_checkpoint (str): ``agarwal2025`` (the default) is the published release: per cell
            type, 90 models from 10-fold cross-validation (Zenodo 10558183). Anything else is a path
            to a directory laid out the same way, ``<cell type>/config.json`` beside that cell
            type's ``best_model_test<k>_val<j>.ckpt`` files; a local path runs only locally.
        cell_types (list[LegNetLentiMPRACellType]): Cell types to predict; each has its own models.
        test_fold (int | None): ``None`` averages all 90 models of a cell type. A fold number 1-10
            averages only the nine models that held that fold out, which gives held-out predictions
            for sequences of the Agarwal library assigned to that fold (Supplementary Table 8).
        add_adapters (bool): Wrap each sequence in the 15 nt lentiMPRA adapters before scoring, as
            in training. Turn it off to score sequences that already include them (230 bp).
        batch_size (int): Sequences per forward pass.
        device (str): Device used for inference.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run MPRA-LegNet on",
        include_in_key=False,
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default=LEGNET_LENTIMPRA_BUNDLED,
        description="Bundled release ('agarwal2025') or a directory of <cell type>/ checkpoints.",
        examples=[LEGNET_LENTIMPRA_BUNDLED],
        reload_on_change=True,
    )
    cell_types: list[LegNetLentiMPRACellType] = ConfigField(
        title="Cell Types",
        default=["HepG2", "K562", "WTC11"],
        min_length=1,
        description="Cell types to predict; each uses its own model ensemble.",
    )
    test_fold: int | None = ConfigField(
        title="Test Fold",
        default=None,
        ge=1,
        le=LEGNET_LENTIMPRA_NUM_FOLDS,
        description="Average only the 9 models that held out this fold (1-10); None averages all 90.",
    )
    add_adapters: bool = ConfigField(
        title="Add Adapters",
        default=True,
        description="Wrap each sequence in the 15 nt lentiMPRA adapters, as in training.",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=512,
        ge=1,
        description="Sequences per forward pass; lower it if memory runs out",
        include_in_key=False,
    )

    @classmethod
    def minimal(cls, **kwargs: Any) -> "LegNetLentiMPRAScoreConfig":
        """One cell type and one test fold's nine models, so infra tests load 9 checkpoints, not 270."""
        kwargs.setdefault("cell_types", ["K562"])
        kwargs.setdefault("test_fold", 1)
        return cast("LegNetLentiMPRAScoreConfig", super().minimal(**kwargs))

    @field_validator("model_checkpoint")
    @classmethod
    def _validate_checkpoint(cls, value: str) -> str:
        """Reject an empty checkpoint; the bundled name or a path passes through."""
        if not value:
            raise ValueError(
                f"model_checkpoint must not be empty; use '{LEGNET_LENTIMPRA_BUNDLED}' or a checkpoint directory"
            )
        return value

    @field_validator("cell_types")
    @classmethod
    def _dedupe_cell_types(cls, value: list[str]) -> list[str]:
        """Drop repeated cell types, keeping the first occurrence's order."""
        return list(dict.fromkeys(value))

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local checkpoint directory isn't present on a remote worker."""
        if self.model_checkpoint == LEGNET_LENTIMPRA_BUNDLED:
            return None
        return (
            f"model_checkpoint points to a local directory not available on device='{device}'. Use the "
            f"bundled '{LEGNET_LENTIMPRA_BUNDLED}' models, or run locally with device='cuda' or device='cpu'."
        )


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return LegNetLentiMPRAScoreInput(sequences=[_EXAMPLE_ELEMENT])


# DNasePeakNoPromoter10096, a 200 bp HepG2 DNase peak (forward orientation, adapters removed) from
# cross-validation fold 1 of the Agarwal et al. 2025 HepG2 library (human_legnet
# datasets/original/HepG2.tsv). Measured HepG2 log2(RNA/DNA) 1.59 in this orientation, 1.18 averaged
# over both orientations.
_EXAMPLE_ELEMENT = (
    "CAACAGTCTGATGACTAGCAGCAAAAAGACATGTAGCTGAAATGCCAGTGCACATAGCTAATGTAAACAAGTTGAGGGGAGCAACGGAAACAGTGCTGTA"
    "AACTGGAAACATGCCACGTGAGTCATGCTGGAAGGATGTGAGGGTGTTGAGTCTGTAGAAAGCAAACAGACTTTGAGACGACTGGGCAGGAATCAGGGTT"
)


@tool(
    key="legnet_lentimpra-score",
    label="MPRA-LegNet lentiMPRA Activity",
    category="sequence_scoring",
    input_class=LegNetLentiMPRAScoreInput,
    config_class=LegNetLentiMPRAScoreConfig,
    output_class=LegNetLentiMPRAScoreOutput,
    metrics_class=LegNetLentiMPRAActivityMetrics,
    description="Predict lentiMPRA activity of 200 bp human regulatory elements in HepG2, K562 and WTC11",
    uses_gpu=True,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=None,
    cacheable=True,
)
def run_legnet_lentimpra_score(
    inputs: LegNetLentiMPRAScoreInput,
    config: LegNetLentiMPRAScoreConfig,
    instance: Any = None,
) -> LegNetLentiMPRAScoreOutput:
    """Predict lentiMPRA log2(RNA/DNA) activity of regulatory elements with MPRA-LegNet.

    Each cell type's prediction is the mean over its cross-validation models of the average of
    the forward and reverse-complement strands, as upstream MPRA-LegNet predicts.

    Args:
        inputs (LegNetLentiMPRAScoreInput): Element sequences to score.
        config (LegNetLentiMPRAScoreConfig): Checkpoint, cell type, fold and runtime configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        LegNetLentiMPRAScoreOutput: Predicted activity per sequence and cell type, in input order.
    """
    added = len(LEGNET_LENTIMPRA_5P_ADAPTER) + len(LEGNET_LENTIMPRA_3P_ADAPTER) if config.add_adapters else 0
    lengths = {len(sequence) + added for sequence in inputs.sequences}
    if min(lengths) < _MIN_MODEL_LENGTH:
        raise ValueError(f"MPRA-LegNet needs at least {_MIN_MODEL_LENGTH} bp per scored sequence (adapters included)")
    if lengths != {LEGNET_LENTIMPRA_MODEL_LENGTH}:
        logger.warning(
            "MPRA-LegNet was trained on %d bp sequences (a 200 bp element plus adapters); other lengths "
            "score with reduced accuracy",
            LEGNET_LENTIMPRA_MODEL_LENGTH,
        )
    logger.debug("Dispatching MPRA-LegNet scoring to the legnet_lentimpra worker")
    output_data = ToolInstance.dispatch(
        "legnet_lentimpra",
        {
            "operation": "score",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "cell_types": list(config.cell_types),
            "test_fold": config.test_fold,
            "add_adapters": config.add_adapters,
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
    return LegNetLentiMPRAScoreOutput(
        results=[
            LegNetLentiMPRAScoreResult(
                sequence=sequence,
                scores=LegNetLentiMPRAActivityMetrics.model_validate(
                    {cell: float(activity[cell][i]) for cell in config.cell_types}
                ),
            )
            for i, sequence in enumerate(inputs.sequences)
        ],
        cell_types=list(config.cell_types),
        model_checkpoint=config.model_checkpoint,
        test_fold=config.test_fold,
        num_models=int(output_data["num_models"]),
    )
