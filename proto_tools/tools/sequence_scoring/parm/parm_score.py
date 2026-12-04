"""PARM promoter activity scoring across human cell lines."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

PARM_CELL_TYPES = ("AGS", "HAP1", "HCT116", "HEK293", "HepG2", "K562", "LNCaP", "MCF7", "U2OS")
PARMCellType = Literal["AGS", "HAP1", "HCT116", "HEK293", "HepG2", "K562", "LNCaP", "MCF7", "U2OS"]
# Upstream ``parm predict --L_max`` default, shared by every pre-trained model. Shorter inputs are
# centered and zero-padded on both flanks to this length; upstream rejects anything longer.
PARM_MAX_LENGTH = 600
# Bundled model name: the staged upstream ``pre_trained_models/`` directory. Any other
# ``model_checkpoint`` is a local directory laid out the same way (``<cell>/*.parm`` folds).
PARM_BUNDLED_MODELS: frozenset[str] = frozenset({"parm"})
# Upstream one-hot alphabet (``PARM_predict.sequence_to_onehot``); ``N`` encodes as all zeros.
_PARM_ALPHABET = frozenset("ACGTN")


def _cell_spec(description: str) -> MetricSpec:
    return {
        "availability": "when requested",
        "type": "float",
        "min": 0.0,
        "max": None,
        "description": description,
        "better_values_are": "context-dependent",
    }


class PARMActivityMetrics(Metrics):
    """Fold-averaged PARM promoter activity predictions (log2 RPM) for one sequence.

    Metrics documented in ``metric_spec``:
        AGS (float): Predicted activity in AGS (stomach adenocarcinoma) cells.
        HAP1 (float): Predicted activity in HAP1 (near-haploid, CML-derived) cells.
        HCT116 (float): Predicted activity in HCT116 (colorectal carcinoma) cells.
        HEK293 (float): Predicted activity in HEK293 (embryonic kidney) cells.
        HepG2 (float): Predicted activity in HepG2 (hepatocellular carcinoma) cells.
        K562 (float): Predicted activity in K562 (chronic myeloid leukemia) cells.
        LNCaP (float): Predicted activity in LNCaP (prostate adenocarcinoma) cells.
        MCF7 (float): Predicted activity in MCF7 (breast adenocarcinoma) cells.
        U2OS (float): Predicted activity in U2OS (osteosarcoma) cells.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "AGS": _cell_spec("Predicted PARM promoter activity (log2 RPM) in AGS cells."),
        "HAP1": _cell_spec("Predicted PARM promoter activity (log2 RPM) in HAP1 cells."),
        "HCT116": _cell_spec("Predicted PARM promoter activity (log2 RPM) in HCT116 cells."),
        "HEK293": _cell_spec("Predicted PARM promoter activity (log2 RPM) in HEK293 cells."),
        "HepG2": _cell_spec("Predicted PARM promoter activity (log2 RPM) in HepG2 cells."),
        "K562": _cell_spec("Predicted PARM promoter activity (log2 RPM) in K562 cells."),
        "LNCaP": _cell_spec("Predicted PARM promoter activity (log2 RPM) in LNCaP cells."),
        "MCF7": _cell_spec("Predicted PARM promoter activity (log2 RPM) in MCF7 cells."),
        "U2OS": _cell_spec("Predicted PARM promoter activity (log2 RPM) in U2OS cells."),
    }


class PARMScoreInput(BaseToolInput):
    """Input for PARM promoter activity scoring.

    Attributes:
        sequences (list[str]): DNA sequence(s) to score, each 1-600 bp. A single string is
            normalized to a one-item list. Sequences are uppercased and may contain only A, C,
            G, T and N (N is encoded as an all-zero position, as upstream does).
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="DNA promoter sequence(s) to score, each at most 600 bp (A, C, G, T, N)",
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
        """Uppercase each sequence and check its alphabet and length against upstream PARM."""
        normalized = []
        for sequence in sequences:
            seq = "".join(sequence.split()).upper()
            if not seq:
                raise ValueError("Sequence cannot be empty")
            invalid = set(seq) - _PARM_ALPHABET
            if invalid:
                raise ValueError(f"Invalid nucleotide characters in sequence: {', '.join(sorted(invalid))}")
            if len(seq) > PARM_MAX_LENGTH:
                raise ValueError(f"PARM scores sequences of at most {PARM_MAX_LENGTH} bp; got {len(seq)} bp")
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


class PARMScoreResult(BaseModel):
    """Per-sequence PARM scoring result.

    Attributes:
        sequence (str): DNA sequence that was scored.
        sequence_length (int): Length of the scored DNA sequence.
        scores (PARMActivityMetrics): Fold-averaged predictions keyed by requested cell type.
    """

    sequence: str = Field(title="Sequence", description="DNA sequence scored by PARM")
    sequence_length: int = Field(title="Sequence Length", description="Length of the scored DNA sequence")
    scores: PARMActivityMetrics = Field(
        title="Activity Scores", description="Fold-averaged PARM predictions (log2 RPM) keyed by cell type"
    )


class PARMScoreOutput(BaseToolOutput):
    """Output from PARM promoter activity scoring.

    Attributes:
        results (list[PARMScoreResult]): Per-sequence PARM predictions, in input order.
        cell_types (list[str]): Cell types included in each result's ``scores``.
    """

    results: list[PARMScoreResult] = Field(title="Results", description="Per-sequence PARM scoring results")
    cell_types: list[str] = Field(title="Cell Types", description="Cell types included in each score dictionary")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> PARMScoreResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[PARMScoreResult]:  # type: ignore[override]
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
                "results": [
                    {
                        "sequence": result.sequence,
                        "sequence_length": result.sequence_length,
                        "scores": dict(result.scores.items()),
                    }
                    for result in self.results
                ],
                "cell_types": self.cell_types,
            }
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            return
        if file_format == "csv":
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sequence_index", "sequence", "sequence_length", *self.cell_types])
                for idx, result in enumerate(self.results):
                    writer.writerow(
                        [
                            idx,
                            result.sequence,
                            result.sequence_length,
                            *[result.scores[cell_type] for cell_type in self.cell_types],
                        ]
                    )
            return
        raise ValueError(f"Unsupported format: {file_format}")


class PARMScoreConfig(BaseConfig):
    """Configuration for PARM promoter activity scoring.

    Attributes:
        cell_types (list[PARMCellType]): Cell-line models to score with; each returns one
            fold-averaged prediction per sequence.
        model_checkpoint (str): ``"parm"`` (the staged upstream ``pre_trained_models``) or a
            local directory with the same layout, one ``<cell>/`` folder of ``*.parm`` folds per
            requested cell type, trained with upstream defaults (L_max 600, filter size 125,
            Poisson loss).
        batch_size (int): Sequences per forward pass. Does not change the predictions.
    """

    cell_types: list[PARMCellType] = ConfigField(
        title="Cell Types",
        default=list(PARM_CELL_TYPES),
        description="PARM cell-line models to score with; each adds one prediction per sequence.",
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="parm",
        description="Bundled model name ('parm') or a local directory of <cell>/*.parm fold files.",
        reload_on_change=True,
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=64,
        ge=1,
        description="Sequences per forward pass (upstream CLI default 1); does not change predictions.",
        include_in_key=False,
    )

    @field_validator("cell_types", mode="before")
    @classmethod
    def normalize_cell_types(cls, value: Any) -> list[Any]:
        """Normalize a single cell type to a list."""
        if isinstance(value, str):
            return [value]
        return value  # type: ignore[no-any-return]

    @model_validator(mode="after")
    def validate_cell_types(self) -> "PARMScoreConfig":
        """Require at least one cell type and no repeats."""
        if not self.cell_types:
            raise ValueError("cell_types cannot be empty")
        if len(set(self.cell_types)) != len(self.cell_types):
            raise ValueError("cell_types must be unique")
        return self

    @field_validator("model_checkpoint")
    @classmethod
    def validate_model_checkpoint(cls, value: str) -> str:
        """Reject an empty checkpoint, which is neither the bundled name nor a path."""
        if not value.strip():
            raise ValueError("model_checkpoint cannot be empty; use 'parm' or a model directory path")
        return value


def example_input() -> Any:
    """Minimal valid input for testing and examples (upstream's CXCR4 and MED16 promoter examples)."""
    return PARMScoreInput(
        sequences=[
            "CTGGGAGGTCCTGTCCGGCTCCGGACTCACTACCGACCACCCGCAAACAGCAGGGTCCCCTGGGCTTCCCAAGCCGCGCACCTCTCC"
            "GCCCCGCCCCTGCGCCCTCCTTCCTCGCGTCTGCCCCTCTCCCCCACCCCGCCTTCTCCCTCCCCGCCCCAGCGGCGCATGCGCCGCG"
            "CTCGGAGCGTGTTTTTATAAAAGTCCGGCCGCGGCCAGAAACTTCAGTTTGTTGGCT",
            "GCAACTAACGTAGTTATTGACTGGAGTTGAGAAAGTGCTCGTTGTTCTACCAAATATAGCTACGGTGGCTGCTGGGAATTACTGGAA"
            "ATGGTCGTATGCAAATAGCCCCGGAGGCGGGGCAGAGCCTGAGCCGCACCGCCCTCCCAGAAGTCTTTGGGAGGCGGCCCCACGCCTC"
            "AGGCGACTGGTTGTTACCGAGGAAGATGGCGGCGCCAGACCCGAGGCGCTAGGGAAG",
        ]
    )


@tool(
    key="parm-score",
    local_only=(
        "parm-score requires a user-staged copy of PARM, whose Oncode evaluation license forbids "
        "distributing it or providing services through it. Run locally with device='cpu'."
    ),
    label="PARM Promoter Activity",
    category="sequence_scoring",
    input_class=PARMScoreInput,
    config_class=PARMScoreConfig,
    output_class=PARMScoreOutput,
    metrics_class=PARMActivityMetrics,
    description="Predict cell-type-specific human promoter activity with the PARM MPRA-trained CNNs",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=64,
    cacheable=True,
)
def run_parm_score(
    inputs: PARMScoreInput,
    config: PARMScoreConfig,
    instance: Any = None,
) -> PARMScoreOutput:
    """Score promoter sequences with the PARM cell-line models.

    Each requested cell type's five fold models score every sequence, and the fold predictions
    are averaged, as ``parm predict`` does. Sequences shorter than 600 bp are centered and
    zero-padded on both flanks to 600 bp, again as upstream does.

    Args:
        inputs (PARMScoreInput): DNA sequences to score.
        config (PARMScoreConfig): Cell types, model location and batching.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        PARMScoreOutput: Per-sequence fold-averaged predictions keyed by cell type.

    Example:
        >>> out = run_parm_score(PARMScoreInput(sequences=["ACGT" * 57]), PARMScoreConfig(cell_types=["K562"]))
        >>> out.results[0].scores["K562"] >= 0.0
        True
    """
    logger.debug("Using local venv for parm scoring")
    output_data = ToolInstance.dispatch(
        "parm",
        {
            "operation": "score",
            "sequences": inputs.sequences,
            "cell_types": config.cell_types,
            "model_checkpoint": config.model_checkpoint,
            "max_length": PARM_MAX_LENGTH,
            "batch_size": config.batch_size,
            "device": config.device,
        },
        instance=instance,
        config=config,
    )

    score_rows = output_data["scores"]
    if len(score_rows) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} PARM score rows, got {len(score_rows)}")

    return PARMScoreOutput(
        results=[
            PARMScoreResult(
                sequence=sequence,
                sequence_length=len(sequence),
                scores=PARMActivityMetrics.model_validate(
                    {cell_type: float(scores[cell_type]) for cell_type in config.cell_types}
                ),
            )
            for sequence, scores in zip(inputs.sequences, score_rows, strict=True)
        ],
        cell_types=list(config.cell_types),
        metadata={"model_checkpoint": config.model_checkpoint, "parm_version": output_data.get("parm_version")},
    )
