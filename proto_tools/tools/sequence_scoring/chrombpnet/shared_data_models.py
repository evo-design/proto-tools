"""Shared input, config, and output models for the ChromBPNet toolkit."""

import math
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.sequence_scoring.chrombpnet.catalog import (
    CHROMBPNET_COLLECTIONS,
    CHROMBPNET_CONTEXT,
    CHROMBPNET_FOLDS,
    CHROMBPNET_OUTPUT,
    CHROMBPNET_OUTPUT_FLANK,
    ChromBPNetFold,
    catalog_entry,
    local_fold_files,
    resolve_local_model,
)
from proto_tools.tools.sequence_scoring.shared_data_models import validate_dna_sequence
from proto_tools.utils import BaseConfig, BaseToolInput, ConfigField, InputField
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

ChromBPNetPadding = Literal["none", "n", "repeat"]


class ChromBPNetSequenceInput(BaseToolInput):
    """DNA sequences for ChromBPNet and BPNet scoring.

    The models read exactly 2,114 bp. A shorter sequence is accepted only when the config's
    ``padding`` says how to fill the window; longer sequences are rejected.

    Attributes:
        sequences (list[str]): DNA sequence(s) of at most 2,114 bp. A single string is
            normalized to a one-item list. ``N`` is encoded as all zeros.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="DNA sequences of at most 2,114 bp; shorter ones need the config's padding",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> Any:
        """Normalize a single DNA sequence to a one-item list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase each sequence and reject non-DNA characters or sequences over 2,114 bp."""
        normalized = [validate_dna_sequence(sequence) for sequence in sequences]
        too_long = [len(sequence) for sequence in normalized if len(sequence) > CHROMBPNET_CONTEXT]
        if too_long:
            raise ValueError(f"sequences must be at most {CHROMBPNET_CONTEXT} bp; got {too_long[0]}")
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


def model_window(sequence: str, padding: str) -> tuple[str, int, int]:
    """Fill the 2,114 bp model window and locate the sequence's centered core in the output.

    ``"n"`` centers the sequence between runs of ``N`` (all-zero one-hot columns). ``"repeat"``
    tiles the sequence from the window's left edge and truncates it to 2,114 bp. In both modes
    the core is the centered interval of the original length, so under ``"repeat"`` it may hold a
    cyclic rotation of the sequence. This follows ``score_chrombpnet.py``'s padding.

    Args:
        sequence (str): Validated DNA sequence of at most 2,114 bp.
        padding (str): ``"none"``, ``"n"`` or ``"repeat"``.

    Returns:
        tuple[str, int, int]: The model window and the core's start and end, 0-based and
            end-exclusive, within the 1,000 bp output.

    Raises:
        ValueError: If ``padding`` is ``"none"`` and the sequence is not 2,114 bp.
    """
    length = len(sequence)
    if padding == "none" and length != CHROMBPNET_CONTEXT:
        raise ValueError(
            f"sequence is {length} bp but the models read exactly {CHROMBPNET_CONTEXT} bp; "
            "pass a full window or set padding='n' or padding='repeat'"
        )
    left = (CHROMBPNET_CONTEXT - length) // 2
    if padding == "repeat":
        window = (sequence * math.ceil(CHROMBPNET_CONTEXT / length))[:CHROMBPNET_CONTEXT]
    else:
        window = "N" * left + sequence + "N" * (CHROMBPNET_CONTEXT - length - left)
    core_start = max(0, left - CHROMBPNET_OUTPUT_FLANK)
    core_end = min(CHROMBPNET_OUTPUT, left + length - CHROMBPNET_OUTPUT_FLANK)
    return window, core_start, core_end


class ChromBPNetModelConfig(BaseConfig):
    """Model selection and runtime settings shared by the ChromBPNet and BPNet tools.

    Attributes:
        model_checkpoint (str): A model name from the bundled catalog (repository name, or its
            ENCODE experiment or annotation accession), or a local model directory or ``.h5``.
        folds (list[ChromBPNetFold]): Cross-validation folds to run and average; ignored by a
            single ``.h5`` file.
        padding (ChromBPNetPadding): How a sequence shorter than 2,114 bp fills the window.
        return_profile (bool): Also return the fold-averaged 1,000 bp profile probabilities.
        batch_size (int): Sequences per forward pass.
        device (str): Device used for inference.
    """

    COLLECTION: ClassVar[str] = "chrombpnet"

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run inference on (e.g. 'cpu', 'cuda', 'cuda:0')",
        include_in_key=False,
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default=CHROMBPNET_COLLECTIONS["chrombpnet"].default_model,
        description="Catalog model name or ENCODE accession, or a local model directory or .h5 file.",
    )
    folds: list[ChromBPNetFold] = ConfigField(
        title="Folds",
        default_factory=lambda: list(CHROMBPNET_FOLDS),
        min_length=1,
        description="Cross-validation folds to run and average; a single .h5 file ignores this.",
    )
    padding: ChromBPNetPadding = ConfigField(
        title="Padding",
        default="none",
        description="Fill for sequences under 2,114 bp: none (reject), n (center in Ns), repeat (tile).",
    )
    return_profile: bool = ConfigField(
        title="Return Profile",
        default=False,
        description="Also return the fold-averaged 1,000 bp profile probabilities per sequence.",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=64,
        ge=1,
        description="Sequences per forward pass; lower if out of memory",
        include_in_key=False,
    )

    @field_validator("model_checkpoint")
    @classmethod
    def resolve_model_checkpoint(cls, value: str) -> str:
        """Accept a catalog name as given, and make a local path absolute after checking it exists."""
        value = value.strip()
        if catalog_entry(value, cls.COLLECTION) is not None:
            return value
        return resolve_local_model(value)

    @field_validator("folds")
    @classmethod
    def check_folds(cls, folds: list[int]) -> list[int]:
        """Reject a fold listed twice."""
        if len(set(folds)) != len(folds):
            raise ValueError("folds must be unique")
        return folds

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local model directory or file is not on a remote worker."""
        if catalog_entry(self.model_checkpoint, self.COLLECTION) is None:
            return f"model_checkpoint {self.model_checkpoint!r} is a local path not available on device='{device}'."
        return None


class ChromBPNetModelInfo(BaseModel):
    """Provenance of the model a call ran.

    Attributes:
        model (str): Repository name of a catalog model, or the local path given.
        revision (str | None): Pinned Hugging Face commit of a catalog model.
        experiment_accession (str | None): ENCODE experiment of a catalog model.
        assay (str | None): Assay of a catalog model.
        target (str | None): ChIP-seq target of a catalog BPNet model.
        biosample (str | None): Biosample of a catalog model.
        variant (str): Model variant run (ChromBPNet ``chrombpnet_nobias``, ``chrombpnet`` or
            ``bias_scaled``; ``bpnet`` for BPNet).
        folds (list[int]): Folds run; empty for a single ``.h5`` file.
        files (list[str]): ``.h5`` file of each fold run, as loaded.
        checkpoint_sha256 (list[str]): SHA-256 of each file, in fold order.
    """

    model: str = Field(title="Model", description="Catalog repository name or local path")
    revision: str | None = Field(default=None, title="Revision", description="Pinned Hugging Face commit")
    experiment_accession: str | None = Field(default=None, title="Experiment", description="ENCODE experiment")
    assay: str | None = Field(default=None, title="Assay", description="Assay the model was trained on")
    target: str | None = Field(default=None, title="Target", description="ChIP-seq target of a BPNet model")
    biosample: str | None = Field(default=None, title="Biosample", description="Biosample the model was trained on")
    variant: str = Field(title="Variant", description="Model variant run")
    folds: list[int] = Field(default_factory=list, title="Folds", description="Folds run")
    files: list[str] = Field(default_factory=list, title="Files", description="Loaded .h5 file of each fold")
    checkpoint_sha256: list[str] = Field(
        default_factory=list, title="Checkpoint SHA-256", description="SHA-256 of each file, in fold order"
    )


def checkpoint_specs(config: ChromBPNetModelConfig, variant: str) -> tuple[list[dict[str, Any]], ChromBPNetModelInfo]:
    """Expand the configured model into one worker checkpoint spec per fold.

    A catalog model expands to the repository, pinned revision and file of each requested
    fold, which the worker downloads into the managed weights cache. A local directory expands
    to its fold files; a single ``.h5`` file is one checkpoint with ``fold=None``.

    Args:
        config (ChromBPNetModelConfig): Validated config.
        variant (str): File variant to load per fold.

    Returns:
        tuple[list[dict[str, Any]], ChromBPNetModelInfo]: The worker specs, and the model
            provenance (files and checksums are filled from the worker's report).
    """
    collection = config.COLLECTION
    spec = CHROMBPNET_COLLECTIONS[collection]
    entry = catalog_entry(config.model_checkpoint, collection)
    folds: list[int] = [int(fold) for fold in config.folds]
    if entry is not None:
        specs: list[dict[str, Any]] = [
            {
                "fold": fold,
                "repo_id": entry.hf_repo,
                "revision": entry.revision,
                "filename": spec.checkpoint_filename(entry.experiment_accession, fold, variant),
            }
            for fold in folds
        ]
        info = ChromBPNetModelInfo(
            model=entry.repo,
            revision=entry.revision,
            experiment_accession=entry.experiment_accession,
            assay=entry.assay,
            target=entry.target or None,
            biosample=entry.biosample,
            variant=variant,
            folds=folds,
        )
        return specs, info
    path = config.model_checkpoint
    if path.endswith(".h5"):
        return [{"fold": None, "path": path}], ChromBPNetModelInfo(model=path, variant=variant)
    files = local_fold_files(path, collection, folds, variant)
    specs = [{"fold": fold, "path": file} for fold, file in zip(folds, files, strict=True)]
    return specs, ChromBPNetModelInfo(model=path, variant=variant, folds=folds)


def finish_model_info(info: ChromBPNetModelInfo, applied: list[dict[str, Any]]) -> ChromBPNetModelInfo:
    """Check the worker ran one checkpoint per requested fold and record its files and checksums.

    Raises:
        RuntimeError: If the worker reports other folds than were requested.
    """
    ran = [entry["fold"] for entry in applied]
    expected: list[int | None] = [*info.folds] if info.folds else [None]
    if ran != expected:
        raise RuntimeError(f"chrombpnet worker ran folds {ran} but {expected} were requested")
    return info.model_copy(
        update={
            "files": [str(entry["file"]) for entry in applied],
            "checkpoint_sha256": [str(entry["sha256"]) for entry in applied],
        }
    )


class ChromBPNetScoreMetrics(Metrics):
    """Count predictions of one model on one sequence.

    Metrics documented in ``metric_spec``:
        log_counts (float): Predicted log(1 + reads) over the 1,000 bp output, mean over folds.
        counts (float): Predicted reads over the 1,000 bp output, mean over folds of
            expm1(log_counts).
        core_counts (float): Predicted reads inside the centered core of the input sequence,
            mean over folds; equals ``counts`` for a full 2,114 bp input.

    Attributes:
        fold_log_counts (list[float]): ``log_counts`` of each fold before averaging.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "log_counts": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted log(1 + reads) over the 1,000 bp output window, mean over folds.",
            "better_values_are": "context-dependent",
        },
        "counts": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted reads over the 1,000 bp output window, mean over folds of expm1(log counts).",
            "better_values_are": "context-dependent",
        },
        "core_counts": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted reads inside the input sequence's centered core, mean over folds.",
            "better_values_are": "context-dependent",
        },
    }

    fold_log_counts: list[float] = Field(
        default_factory=list, title="Fold Log Counts", description="log_counts of each fold before averaging"
    )


class ChromBPNetSequenceResult(BaseModel):
    """Scores of one input sequence.

    Attributes:
        sequence (str): Input DNA sequence.
        sequence_length (int): Length of the input sequence.
        core_start (int): Start of the sequence's centered core in the 1,000 bp output (0-based).
        core_end (int): End-exclusive end of the core in the output.
        scores (ChromBPNetScoreMetrics): Count predictions.
    """

    sequence: str = Field(title="Sequence", description="DNA sequence provided to the tool")
    sequence_length: int = Field(title="Sequence Length", description="Length of the provided sequence")
    core_start: int = Field(title="Core Start", description="0-based start of the sequence core in the output window")
    core_end: int = Field(title="Core End", description="End-exclusive end of the sequence core in the output window")
    scores: ChromBPNetScoreMetrics = Field(title="Scores", description="Count predictions of the model")


def worker_payload(
    operation: str,
    config: ChromBPNetModelConfig,
    windows: list[str],
    cores: list[tuple[int, int]],
    specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the dispatch payload shared by both tools."""
    return {
        "operation": operation,
        "sequences": windows,
        "cores": cores,
        "checkpoints": specs,
        "return_profile": config.return_profile,
        "batch_size": config.batch_size,
        "device": config.device,
        "verbose": config.verbose,
    }


def prepare_windows(sequences: list[str], padding: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Return the model window and output-relative core of every sequence."""
    prepared = [model_window(sequence, padding) for sequence in sequences]
    return [window for window, _, _ in prepared], [(start, end) for _, start, end in prepared]


def score_metrics(row: dict[str, Any]) -> ChromBPNetScoreMetrics:
    """Build the metrics of one worker row."""
    return ChromBPNetScoreMetrics.model_validate(
        {
            "log_counts": float(row["log_counts"]),
            "counts": float(row["counts"]),
            "core_counts": float(row["core_counts"]),
            "fold_log_counts": [float(value) for value in row["fold_log_counts"]],
        }
    )
