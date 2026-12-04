"""DeepSTARR-embryo tissue enhancer activity and DNA accessibility in the Drosophila embryo."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator, model_validator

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

EMBRYO_SEQ_LENGTH = 1001
# Bundled model ensembles (Zenodo 8011697), downloaded by setup.sh, and the tissues each one has a model
# for. Any other model_checkpoint is a directory of your own Results_fold*_<tissue>_rep*/Model.{json,h5}.
EMBRYO_BUNDLED_TISSUES: dict[str, tuple[str, ...]] = {
    "enhancer_activity": ("brain_VNC", "muscle", "epidermis", "Gut", "brain_spec"),
    "accessibility": ("brain", "CNS", "epidermis", "midgut", "somaticmuscle", "visceralmuscle"),
}
EMBRYO_BUNDLED_MODELS: frozenset[str] = frozenset(EMBRYO_BUNDLED_TISSUES)

_ACTIVITY_DESCRIPTIONS = {
    "brain_VNC": "central nervous system (brain and ventral nerve cord)",
    "muscle": "muscle",
    "Gut": "gut",
    "brain_spec": "brain only (brain-specific)",
}
_ACCESSIBILITY_DESCRIPTIONS = {
    "brain": "brain",
    "CNS": "central nervous system",
    "midgut": "midgut",
    "somaticmuscle": "somatic muscle",
    "visceralmuscle": "visceral muscle",
}


def _activity_spec(tissue: str) -> MetricSpec:
    return {
        "availability": "when requested with model_checkpoint='enhancer_activity'",
        "type": "float",
        "min": 0.0,
        "max": 1.0,
        "description": f"Mean predicted probability of enhancer activity in the {tissue} across the fold models.",
        "better_values_are": "context-dependent",
    }


def _accessibility_spec(tissue: str) -> MetricSpec:
    return {
        "availability": "when requested with model_checkpoint='accessibility'",
        "type": "float",
        "min": None,
        "max": None,
        "description": f"Mean predicted normalized DNA accessibility in the {tissue} across the fold models.",
        "better_values_are": "context-dependent",
    }


class DeepSTARREmbryoMetrics(Metrics):
    """Per-tissue DeepSTARR-embryo predictions for one 1,001 bp sequence, keyed by tissue.

    Each value is the mean over the ensemble's fold and replicate models for that tissue, leaving out
    published models whose weights are NaN.
    ``enhancer_activity`` tissues (``brain_VNC``, ``muscle``, ``epidermis``, ``Gut``, ``brain_spec``)
    are probabilities in [0, 1]; ``accessibility`` tissues (``brain``, ``CNS``, ``epidermis``,
    ``midgut``, ``somaticmuscle``, ``visceralmuscle``) are unbounded regression outputs. ``epidermis``
    exists in both, so its range follows the checkpoint that produced it.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        **{tissue: _activity_spec(label) for tissue, label in _ACTIVITY_DESCRIPTIONS.items()},
        **{tissue: _accessibility_spec(label) for tissue, label in _ACCESSIBILITY_DESCRIPTIONS.items()},
        "epidermis": {
            "availability": "when requested",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Epidermis: activity probability (enhancer_activity) or normalized accessibility.",
            "better_values_are": "context-dependent",
        },
    }


# Input:
DeepSTARREmbryoScoreInput = DeepSTARRSequencesInput


class DeepSTARREmbryoScoreConfig(BaseConfig):
    """Configuration for DeepSTARR-embryo scoring.

    Attributes:
        model_checkpoint (str): ``"enhancer_activity"`` (tissue enhancer-activity classifiers) or
            ``"accessibility"`` (tissue DNA-accessibility regressors), both published ensembles
            downloaded by setup.sh, or a directory of your own models laid out like the Zenodo
            archives (``Results_fold<NN>_<tissue>[_DeepSTARR2]_rep<N>/Model.json`` + ``Model.h5``).
        tissues (list[str] | None): Tissues to predict; ``None`` predicts every tissue the
            checkpoint has models for.
        batch_size (int): Sequences per forward pass; does not change the predictions.
    """

    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="enhancer_activity",
        description="Bundled ensemble ('enhancer_activity' or 'accessibility') or a directory of Keras models.",
        reload_on_change=True,
    )
    tissues: list[str] | None = ConfigField(
        title="Tissues",
        default=None,
        description="Tissues to predict; None predicts every tissue the checkpoint has models for.",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=32,
        ge=1,
        description="Sequences per forward pass (Keras predict default); does not change predictions.",
        include_in_key=False,
    )

    @field_validator("tissues", mode="before")
    @classmethod
    def normalize_tissues(cls, value: Any) -> Any:
        """Normalize a single tissue name to a list."""
        if isinstance(value, str):
            return [value]
        return value

    @model_validator(mode="after")
    def validate_tissues(self) -> "DeepSTARREmbryoScoreConfig":
        """Require unique tissues that the bundled checkpoint has models for."""
        if self.tissues is None:
            return self
        if not self.tissues:
            raise ValueError("tissues cannot be empty; use None for every tissue")
        if len(set(self.tissues)) != len(self.tissues):
            raise ValueError("tissues must be unique")
        available = EMBRYO_BUNDLED_TISSUES.get(self.model_checkpoint)
        if available is not None:
            unknown = [tissue for tissue in self.tissues if tissue not in available]
            if unknown:
                raise ValueError(
                    f"{self.model_checkpoint!r} has no models for {unknown}; choose from {list(available)}"
                )
        return self

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local model directory isn't present on a remote worker."""
        return local_checkpoint_on_remote(self.model_checkpoint, EMBRYO_BUNDLED_MODELS, device)


class DeepSTARREmbryoScoreResult(BaseModel):
    """DeepSTARR-embryo predictions for one sequence.

    Attributes:
        sequence (str): DNA sequence that was scored.
        scores (DeepSTARREmbryoMetrics): Ensemble-mean prediction keyed by tissue.
    """

    sequence: str = Field(title="Sequence", description="DNA sequence scored by DeepSTARR-embryo")
    scores: DeepSTARREmbryoMetrics = Field(title="Tissue Scores", description="Ensemble-mean prediction per tissue")


class DeepSTARREmbryoScoreOutput(BaseToolOutput):
    """Output from DeepSTARR-embryo scoring.

    Attributes:
        results (list[DeepSTARREmbryoScoreResult]): Per-sequence predictions, in input order.
        model_checkpoint (str): Ensemble the predictions came from.
        tissues (list[str]): Tissues included in each result's ``scores``.
        models_per_tissue (dict[str, int]): Number of fold/replicate models averaged per tissue (models
            with NaN weights are left out).
    """

    results: list[DeepSTARREmbryoScoreResult] = Field(
        title="Results", description="Per-sequence DeepSTARR-embryo predictions"
    )
    model_checkpoint: str = Field(title="Model / Checkpoint", description="Ensemble the predictions came from")
    tissues: list[str] = Field(title="Tissues", description="Tissues included in each result's scores")
    models_per_tissue: dict[str, int] = Field(
        title="Models per Tissue", description="Number of fold/replicate models averaged per tissue"
    )

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> DeepSTARREmbryoScoreResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[DeepSTARREmbryoScoreResult]:  # type: ignore[override]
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
        rows = [{"sequence": r.sequence, **{t: r.scores[t] for t in self.tissues}} for r in self.results]
        if file_format == "json":
            data = {
                "results": rows,
                "model_checkpoint": self.model_checkpoint,
                "tissues": self.tissues,
                "models_per_tissue": self.models_per_tissue,
            }
            path.write_text(json.dumps(data, indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sequence_index", "sequence", *self.tissues])
                writer.writeheader()
                for index, row in enumerate(rows):
                    writer.writerow({"sequence_index": index, **row})
            return
        raise ValueError(f"Unsupported format: {file_format}")


def example_input() -> DeepSTARREmbryoScoreInput:
    """Return a 1,001 bp tile of the CNS enhancer VT6035 from the fold01 test set (Zenodo 8011697)."""
    return DeepSTARREmbryoScoreInput(
        sequences=[
            "TGGCAAAGTCACCCTGTAATTTGATGTGAAAGCTGCAGCAATTGAAATCACTTACCTCATGTGATTCTCTTGGCCCGATTCCGCCGATTTTACTGGGGAG"
            "GCTCGCCAGGAGCGGACTTGAAAGTATATTTAGACGGATGCGGATGTTCCTTTGGGCAGGGCCACCTGCAAGCAGAAACGAGAGGGGAGACATGGCAACA"
            "ATAATAACCAGTGAGCAACAGTTTGTTTGCGGTGTTTATGTTTACGCGAAATATTCAAACGGCCCGCGGTACAGTCTTCCCCTTTTCCCTTTGCTTTCAG"
            "TTTTGGTTCCACTTCCACACACACACACAAACACATGCATACTTGCATACGTGTGTGGGAAGAACGGACAGGGGGGCAAAAGCAAATCAAGCGAAAATTT"
            "ATTTGCAGTCAATATATGTATATGTACATCCATATGTATGCAAAAGTCACCAACACAACGAAACTAAGGCTGCGTCTGCGTGGAAAGAAGAGCAAAAATA"
            "TTCTAACTCTAATTGGAAAGGGAATGGGAATTGGAATTGCCTTCGGGGGGGCATTGCAAATTTTACATTTCCAACTATTCCAATTCGAAACGAGCAGTGC"
            "TGTGCGGTGCGGTTTCGGTGCTAACAAATCAAATTAATTGTATCTATATCTAGAAGAGCTGTATGTGCGTGCATCTCCTCGACCAGTCAGTCTTCTCTGC"
            "TTTTCTTCTAGATTCTAGACGGGGGGCCTCTCCTCGTTCTCTCCCTCTCACCATTCTGGTTTGCTTTTGGCTGCCAGCAGGGAAAAAAAGTTGTGTCTTT"
            "CTTGCCATGCCGCCTCCTCTTTGTTCCCTTCTTACCCACTGCTTTTCGTGCACTTTTGTACACGGTTTTGCTTTTTTTATTTTGTTATTCTCGTCTCGCC"
            "TCTCTCTCGCTCCTGCCTCTCTCCCTCTCTTTGCCTTACATTGTCTCTCATTATTCATTGAACGACAACGGCAACGTCACCCCCTATCCCCTGGCCCAGC"
            "A"
        ]
    )


@tool(
    key="deepstarr-embryo-score",
    label="DeepSTARR-embryo Tissue Enhancer Score",
    category="sequence_scoring",
    input_class=DeepSTARREmbryoScoreInput,
    config_class=DeepSTARREmbryoScoreConfig,
    output_class=DeepSTARREmbryoScoreOutput,
    metrics_class=DeepSTARREmbryoMetrics,
    description="Predict tissue enhancer activity or DNA accessibility of 1,001 bp Drosophila embryo sequences",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=2000,
    cacheable=True,
)
def run_deepstarr_embryo_score(
    inputs: DeepSTARREmbryoScoreInput,
    config: DeepSTARREmbryoScoreConfig,
    instance: Any = None,
) -> DeepSTARREmbryoScoreOutput:
    """Predict per-tissue enhancer activity or accessibility with a DeepSTARR-embryo ensemble.

    Args:
        inputs (DeepSTARREmbryoScoreInput): DNA sequences, 1,001 bp for the bundled ensembles.
        config (DeepSTARREmbryoScoreConfig): Ensemble, tissues and batch size.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepSTARREmbryoScoreOutput: Per-sequence ensemble-mean predictions keyed by tissue.

    Examples:
        >>> out = run_deepstarr_embryo_score(example_input(), DeepSTARREmbryoScoreConfig(tissues=["Gut"]))
        >>> out.results[0].scores["Gut"]  # doctest: +SKIP
    """
    if config.model_checkpoint in EMBRYO_BUNDLED_MODELS:
        check_sequence_lengths(inputs.sequences, EMBRYO_SEQ_LENGTH, "DeepSTARR-embryo")
    # Bundled ensembles report tissues in the paper's order; a custom directory, in sorted folder order.
    requested = config.tissues or list(EMBRYO_BUNDLED_TISSUES.get(config.model_checkpoint, ())) or None
    logger.debug("Using local venv for deepstarr embryo score")
    payload = ToolInstance.dispatch(
        "deepstarr",
        {
            "operation": "score_embryo",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "tissues": requested,
            "batch_size": config.batch_size,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    tissues = list(payload["tissues"])
    rows = payload["scores"]
    if len(rows) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} DeepSTARR-embryo score rows, got {len(rows)}")
    return DeepSTARREmbryoScoreOutput(
        results=[
            DeepSTARREmbryoScoreResult(
                sequence=sequence,
                scores=DeepSTARREmbryoMetrics.model_validate({t: float(row[t]) for t in tissues}),
            )
            for sequence, row in zip(inputs.sequences, rows, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
        tissues=tissues,
        models_per_tissue={k: int(v) for k, v in payload["models_per_tissue"].items()},
    )
