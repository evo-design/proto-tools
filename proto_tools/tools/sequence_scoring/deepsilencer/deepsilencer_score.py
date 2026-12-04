"""DeepSilencer silencer classification of 200 bp DNA sequences."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

#: Input length fixed by the network: the flattened convolution output feeds a dense layer.
DEEPSILENCER_SEQ_LENGTH = 200

#: Bundled weight files from the upstream repository, downloaded by ``setup.sh``. Any other
#: ``model_checkpoint`` value is a path to the user's own Keras weights file.
DEEPSILENCER_BUNDLED_MODELS: frozenset[str] = frozenset({"kmer_seq", "kmer_seq_self_projection"})


class DeepSilencerMetrics(Metrics):
    """DeepSilencer prediction for one 200 bp sequence.

    Metrics documented in ``metric_spec``:
        silencer_probability (float): Sigmoid output, the probability the sequence is a silencer.
        silencer_logit (float): Pre-sigmoid output of the final dense layer.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "silencer_probability": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "description": "Predicted probability that the sequence is a K562 silencer.",
            "better_values_are": "context-dependent",
        },
        "silencer_logit": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Pre-sigmoid logit of the DeepSilencer output unit.",
            "better_values_are": "context-dependent",
        },
    }
    primary_metric: str | None = Field(
        default="silencer_probability", title="Primary Metric", description="Primary ranking metric"
    )
    silencer_probability: float = Field(title="Silencer Probability", description="Predicted silencer probability")
    silencer_logit: float = Field(title="Silencer Logit", description="Pre-sigmoid logit of the output unit")


class DeepSilencerScoreInput(BaseToolInput):
    """DNA sequences to classify as silencer or non-silencer.

    Attributes:
        sequences (list[str]): DNA sequences of exactly 200 bp containing only A, C, G and T.
            Lowercase is uppercased; a single string is normalized to a one-item list. Longer or
            shorter sequences are rejected rather than padded or cropped.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="200 bp DNA sequences (A/C/G/T only) to classify",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> list[Any]:
        """Normalize a single sequence to a one-item list."""
        if isinstance(value, str):
            return [value]
        return value  # type: ignore[no-any-return]

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase each sequence and enforce the model's 200 bp ACGT contract."""
        normalized = []
        for index, sequence in enumerate(sequences):
            seq = sequence.strip().upper()
            if len(seq) != DEEPSILENCER_SEQ_LENGTH:
                raise ValueError(f"sequences[{index}] must be exactly {DEEPSILENCER_SEQ_LENGTH} bp; got {len(seq)}")
            invalid = sorted(set(seq) - set("ACGT"))
            if invalid:
                raise ValueError(f"sequences[{index}] contains characters other than A, C, G, T: {invalid}")
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


class DeepSilencerScoreConfig(BaseConfig):
    """Configuration for DeepSilencer scoring.

    Attributes:
        model_checkpoint (str): ``"kmer_seq"`` (default; upstream's model trained on all 4,000
            K562 sequences, used for its genome-wide predictions), ``"kmer_seq_self_projection"``
            (trained on the 80% split behind the reported test AUC), or a path to a Keras weights
            ``.h5`` file saved from upstream's DeepSilencer architecture.
        batch_size (int): Sequences per forward pass. Does not change results.
    """

    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="kmer_seq",
        description="Bundled weights ('kmer_seq' or 'kmer_seq_self_projection') or a path to a Keras .h5 file.",
        reload_on_change=True,
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=32,
        ge=1,
        description="Sequences per forward pass; affects speed and memory only.",
        include_in_key=False,
    )

    @field_validator("model_checkpoint")
    @classmethod
    def validate_model_checkpoint(cls, value: str) -> str:
        """Reject an empty checkpoint, which is neither a bundled name nor a path."""
        if not value.strip():
            raise ValueError("model_checkpoint must be 'kmer_seq', 'kmer_seq_self_projection' or a .h5 path")
        return value

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """A local weights file exists only on this machine, so no remote worker can read it."""
        if self.model_checkpoint not in DEEPSILENCER_BUNDLED_MODELS:
            return (
                f"model_checkpoint points to a local file not available on device='{device}'. Use a bundled "
                f"model ({', '.join(sorted(DEEPSILENCER_BUNDLED_MODELS))}), or run locally with device='cpu'."
            )
        return None


class DeepSilencerScoreResult(BaseModel):
    """DeepSilencer prediction for one sequence.

    Attributes:
        sequence (str): The 200 bp sequence that was scored.
        metrics (DeepSilencerMetrics): Silencer probability and logit.
    """

    sequence: str = Field(title="Sequence", description="Scored 200 bp DNA sequence")
    metrics: DeepSilencerMetrics = Field(title="Metrics", description="Silencer probability and logit")


class DeepSilencerScoreOutput(BaseToolOutput):
    """DeepSilencer predictions for a batch of sequences.

    Attributes:
        results (list[DeepSilencerScoreResult]): One prediction per input sequence, in input order.
        model_checkpoint (str): The weights that produced the predictions.
    """

    results: list[DeepSilencerScoreResult] = Field(title="Results", description="Per-sequence predictions")
    model_checkpoint: str = Field(title="Model / Checkpoint", description="Weights used for prediction")

    def __len__(self) -> int:
        """Return the number of per-sequence results."""
        return len(self.results)

    def __getitem__(self, index: int) -> DeepSilencerScoreResult:
        """Return one per-sequence result."""
        return self.results[index]

    def __iter__(self) -> Iterator[DeepSilencerScoreResult]:  # type: ignore[override]
        """Iterate over per-sequence results."""
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported export formats."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default export format."""
        return "json"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Export predictions as JSON or a flat CSV table."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json", include={"results", "model_checkpoint"}), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence_index", "sequence", "silencer_probability", "silencer_logit"])
                for index, result in enumerate(self.results):
                    writer.writerow(
                        [index, result.sequence, result.metrics.silencer_probability, result.metrics.silencer_logit]
                    )
            return
        raise ValueError(f"Unsupported format: {file_format}")


# Two 200 bp K562 MPRA elements from upstream's held-out test set (data/test_mat.hkl): one from the
# repressive (silencer) class and one from the active (non-silencer) class.
_EXAMPLE_SILENCER = (
    "AATATTTTTGTTGTTGTTCCTTTTTCTGAAGAATTTCAAATGACCTCTCTTTGAGTTTGCTGGTTTTTTTCTTCTGCTTAATCAAGTCTGCTGCTGAACCC"
    "CTCTAGTGATCTTTTCAGTTCAGTTATTGTATTCTTCAGGTCCAAAATTTCTGTCTGCCTCTTTTTAATATTTTCTTTCTCTCTGTTGATATTCTGACT"
)
_EXAMPLE_NON_SILENCER = (
    "TAAGGCGGTAATTTTATTAGGAAAGGTTTAGGGGGTGGATTCTGATATTAGGTGATTGGCGGAAGCAAAGGGGAGGCCTGGAAAGTGCTCAGGCATGCGC"
    "AGTTCCCTCTTCATGTTATCTCATGGGGGGCATGTGCAAATTCCGGGGGTGGTTAGTATGTAACATGCACTGGAAATTCGGGCTGTGACATCAGCAAGCT"
)


def example_input() -> DeepSilencerScoreInput:
    """Two 200 bp K562 MPRA elements from upstream's held-out test set: a silencer and a non-silencer."""
    return DeepSilencerScoreInput(sequences=[_EXAMPLE_SILENCER, _EXAMPLE_NON_SILENCER])


@tool(
    key="deepsilencer-score",
    label="DeepSilencer Silencer Score",
    category="sequence_scoring",
    input_class=DeepSilencerScoreInput,
    config_class=DeepSilencerScoreConfig,
    output_class=DeepSilencerScoreOutput,
    metrics_class=DeepSilencerMetrics,
    description="Predict whether 200 bp DNA sequences are K562 silencers with the DeepSilencer CNN",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=10000,
    cacheable=True,
)
def run_deepsilencer_score(
    inputs: DeepSilencerScoreInput,
    config: DeepSilencerScoreConfig,
    instance: Any = None,
) -> DeepSilencerScoreOutput:
    """Classify 200 bp DNA sequences as silencers with DeepSilencer.

    DeepSilencer combines a CNN over the one-hot sequence with a dense network over its 5-mer
    count spectrum, trained on K562 MPRA elements (Jayavelu et al. 2020) to separate the most
    repressive from the most active uncharacterized CREs.

    Args:
        inputs (DeepSilencerScoreInput): 200 bp DNA sequences to score.
        config (DeepSilencerScoreConfig): Checkpoint and batch size.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepSilencerScoreOutput: Per-sequence silencer probability and logit.

    Examples:
        >>> result = run_deepsilencer_score(example_input(), DeepSilencerScoreConfig())
        >>> result.results[0].metrics.silencer_probability

    See Also:
        - Tool GitHub: https://github.com/xy-chen16/DeepSilencer
        - Paper: https://doi.org/10.1093/nar/gkaa839
    """
    logger.debug("Dispatching %d sequences to DeepSilencer", len(inputs.sequences))
    payload = ToolInstance.dispatch(
        "deepsilencer",
        {
            "operation": "score",
            "sequences": inputs.sequences,
            "model_checkpoint": config.model_checkpoint,
            "batch_size": config.batch_size,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    probabilities, logits = payload["probabilities"], payload["logits"]
    if len(probabilities) != len(inputs.sequences) or len(logits) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} DeepSilencer predictions, got {len(probabilities)}")
    return DeepSilencerScoreOutput(
        results=[
            DeepSilencerScoreResult(
                sequence=sequence,
                metrics=DeepSilencerMetrics(silencer_probability=float(prob), silencer_logit=float(logit)),
            )
            for sequence, prob, logit in zip(inputs.sequences, probabilities, logits, strict=True)
        ],
        model_checkpoint=config.model_checkpoint,
        metadata={"model_checkpoint": config.model_checkpoint, "seq_length": DEEPSILENCER_SEQ_LENGTH},
    )
