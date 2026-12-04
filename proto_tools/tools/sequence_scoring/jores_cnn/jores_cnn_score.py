"""EUGENe Jores 2021 plant core promoter STARR-seq enrichment scoring."""

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar, cast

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

JORES_CNN_SEQUENCE_LENGTH = 170

#: Bundled checkpoint names, which ``setup.sh`` downloads, and the assay system each was trained on
#: (Jores et al., 2021 STARR-seq). Any other ``model_checkpoint`` is a path to your own checkpoint.
JORES_CNN_SYSTEMS: dict[str, str] = {
    "leaf": "tobacco leaf",
    "proto": "maize protoplast",
    "combined": "tobacco leaf and maize protoplast pooled",
}


class JoresCNNScoreMetrics(Metrics):
    """Predicted STARR-seq enrichment for one plant core promoter.

    Metrics documented in ``metric_spec``:
        enrichment (float): Predicted log2 STARR-seq enrichment (promoter strength) in the
            checkpoint's assay system. Higher means a stronger promoter.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "enrichment": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted log2 STARR-seq enrichment in the checkpoint's assay system.",
            "better_values_are": "context-dependent",
        },
    }


class JoresCNNScoreInput(BaseToolInput):
    """Input for Jores 2021 plant promoter scoring.

    Attributes:
        sequences (list[str]): Plant core promoter sequence(s), each exactly 170 bp (-165 to +5
            around the TSS, the Jores et al. 2021 library design). A single string is normalized to
            a one-item list. Case is ignored; A, C, G, T and N are accepted, N encoding as all zeros.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="170 bp plant core promoter DNA sequence(s) (-165 to +5 around the TSS)",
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
        """Uppercase each sequence and check its alphabet and its 170 bp length."""
        normalized = []
        for sequence in sequences:
            seq = sequence.upper().replace(" ", "").replace("\n", "")
            invalid = set(seq) - set("ACGTN")
            if invalid:
                raise ValueError(f"Invalid nucleotide characters in sequence: {', '.join(sorted(invalid))}")
            if len(seq) != JORES_CNN_SEQUENCE_LENGTH:
                raise ValueError(f"Jores CNN sequences must be exactly {JORES_CNN_SEQUENCE_LENGTH} bp; got {len(seq)}")
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


class JoresCNNScoreResult(BaseModel):
    """Per-sequence Jores CNN prediction.

    Attributes:
        sequence (str): DNA sequence that was scored.
        scores (JoresCNNScoreMetrics): Predicted enrichment for this sequence.
    """

    sequence: str = Field(title="Sequence", description="Promoter sequence that was scored")
    scores: JoresCNNScoreMetrics = Field(title="Scores", description="Predicted STARR-seq enrichment")


class JoresCNNScoreOutput(BaseToolOutput):
    """Output from Jores 2021 plant promoter scoring.

    Attributes:
        results (list[JoresCNNScoreResult]): Per-sequence predictions, in input order.
        model_checkpoint (str): Bundled checkpoint name or custom checkpoint path that was used.
        system (str): Assay system the bundled checkpoint was trained on, or ``"custom checkpoint"``.
    """

    results: list[JoresCNNScoreResult] = Field(title="Results", description="Per-sequence predictions")
    model_checkpoint: str = Field(
        title="Model Checkpoint", description="Bundled checkpoint name or custom checkpoint path"
    )
    system: str = Field(title="Assay System", description="STARR-seq system the bundled checkpoint was trained on")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> JoresCNNScoreResult:
        """Return a per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[JoresCNNScoreResult]:  # type: ignore[override]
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
                "system": self.system,
                "results": [{"sequence": r.sequence, "enrichment": r.scores["enrichment"]} for r in self.results],
            }
            path.write_text(json.dumps(data, indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["sequence_index", "sequence", "model_checkpoint", "enrichment"])
                for idx, result in enumerate(self.results):
                    writer.writerow([idx, result.sequence, self.model_checkpoint, result.scores["enrichment"]])
            return
        raise ValueError(f"Unsupported format: {file_format}")


class JoresCNNScoreConfig(BaseConfig):
    """Configuration for Jores 2021 plant promoter scoring.

    Attributes:
        model_checkpoint (str): Bundled EUGENe checkpoint, one per assay system: ``leaf`` (tobacco
            leaf, ssHybrid CNN-LSTM, the default), ``proto`` (maize protoplast, Jores21CNN) or
            ``combined`` (both systems pooled into one target, Jores21CNN). Each is the best of
            EUGENe's trained models for its system. Anything else is a path to your own EUGENe
            ``Jores21CNN`` or single-strand ``Hybrid`` Lightning checkpoint for 170 bp input with
            one output; a local path runs only locally.
        num_dropout_passes (int): Forward passes averaged per sequence. Upstream EUGENe's
            Jores21CNN (``proto``, ``combined``) keeps its first-block dropout on at inference, so
            each pass is a random draw; averaging more passes lowers that noise. The ``leaf``
            Hybrid is deterministic and always runs one pass.
        batch_size (int): Sequences per forward pass. With a fixed ``seed``, Jores21CNN dropout
            draws depend on the batching, so changing it changes ``proto``/``combined`` values.
        device (str): Device used for inference.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run the Jores CNN on",
        include_in_key=False,
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="leaf",
        description="Bundled model ('leaf', 'proto' or 'combined') or a path to your own EUGENe .ckpt.",
        examples=["leaf", "proto", "combined"],
        reload_on_change=True,
    )
    num_dropout_passes: int = ConfigField(
        title="Dropout Passes",
        default=1,
        ge=1,
        description="Stochastic forward passes averaged per sequence (Jores21CNN checkpoints only)",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=128,
        ge=1,
        description="Sequences per forward pass; lower it if memory runs out",
        include_in_key=False,
    )

    @classmethod
    def minimal(cls, **kwargs: Any) -> "JoresCNNScoreConfig":
        """A stochastic checkpoint, so the seed tests see the inference dropout the tool samples."""
        kwargs.setdefault("model_checkpoint", "proto")
        return cast("JoresCNNScoreConfig", super().minimal(**kwargs))

    @field_validator("model_checkpoint")
    @classmethod
    def _validate_checkpoint(cls, value: str) -> str:
        """Reject an empty checkpoint; a bundled name or a path passes through."""
        if not value:
            raise ValueError("model_checkpoint must not be empty; use 'leaf', 'proto', 'combined' or a .ckpt path")
        return value

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local checkpoint path isn't present on a remote worker."""
        if self.model_checkpoint in JORES_CNN_SYSTEMS:
            return None
        return (
            f"model_checkpoint points to a local file not available on device='{device}'. Use a bundled "
            f"model ({', '.join(JORES_CNN_SYSTEMS)}), or run locally with device='cuda' or device='cpu'."
        )


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return JoresCNNScoreInput(sequences=[_EXAMPLE_PROMOTER])


# Arabidopsis AT2G28400 core promoter (-165 to +5 around the TSS), a strong promoter (measured tobacco-leaf
# log2 enrichment 5.15) from the held-out test set of EUGENe's jores21 benchmark (Zenodo 7140083).
_EXAMPLE_PROMOTER = (
    "CCCTTGACAGTCATCGTTTCGTTTGGATAAAATCGCAAACTTCTACGAAATTTCCAAGGGCATTTCCGTAATTTCGTAGAAAACG"
    "GTGACCAAAAGAAATTAACACGAGGAGGTTGAAGTCTATGTCTATCCATTGACCTTCACCAATATATAAAGAAGCAAAACCCAAA"
)


@tool(
    key="jores_cnn-score",
    label="Jores 2021 Plant Promoter Score",
    category="sequence_scoring",
    input_class=JoresCNNScoreInput,
    config_class=JoresCNNScoreConfig,
    output_class=JoresCNNScoreOutput,
    metrics_class=JoresCNNScoreMetrics,
    description="Predict plant core promoter STARR-seq enrichment (tobacco leaf / maize protoplast) with EUGENe CNNs",
    uses_gpu=True,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=None,
    stochastic=True,
    cacheable=True,
)
def run_jores_cnn_score(
    inputs: JoresCNNScoreInput,
    config: JoresCNNScoreConfig,
    instance: Any = None,
) -> JoresCNNScoreOutput:
    """Predict STARR-seq enrichment of 170 bp plant core promoters.

    Args:
        inputs (JoresCNNScoreInput): 170 bp promoter sequences to score.
        config (JoresCNNScoreConfig): Checkpoint and runtime configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        JoresCNNScoreOutput: One predicted enrichment per sequence, in input order.
    """
    output_data = ToolInstance.dispatch(
        "jores_cnn",
        {
            "operation": "score",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "num_dropout_passes": config.num_dropout_passes,
            "batch_size": config.batch_size,
            "device": config.device,
            "seed": config.seed,
        },
        instance=instance,
        config=config,
    )
    enrichments = output_data["enrichment"]
    if len(enrichments) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} Jores CNN predictions, got {len(enrichments)}")
    return JoresCNNScoreOutput(
        results=[
            JoresCNNScoreResult(
                sequence=sequence, scores=JoresCNNScoreMetrics.model_validate({"enrichment": float(value)})
            )
            for sequence, value in zip(inputs.sequences, enrichments, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
        system=JORES_CNN_SYSTEMS.get(config.model_checkpoint, "custom checkpoint"),
    )
