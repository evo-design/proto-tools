"""CLEAN enzyme commission (EC) number prediction from protein sequence."""

import logging
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# Characters the ESM-1b alphabet maps to a real token: the 20 canonical amino acids plus the
# ambiguity / rare codes X, B, Z, U and O. Anything else would become ESM's <unk> token.
CLEAN_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO")

# ESM-1b's positional embedding covers 1,024 tokens; upstream CLEAN embeds sequences with
# fair-esm's extract script, which truncates each sequence to its first 1,022 residues.
CLEAN_MAX_RESIDUES = 1022


class CLEANPredictInput(BaseToolInput):
    """Input for CLEAN EC number prediction.

    Attributes:
        sequences (list[str]): Protein sequences to annotate. A single string is normalized to
            a one-element list. Residues past position 1,022 are ignored, as upstream does.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences to annotate; residues past 1,022 are ignored, as upstream",
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_to_list(cls, value: Any) -> Any:
        """Normalize a single sequence string into a one-element list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def _validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Require non-empty uppercase sequences in the ESM-1b alphabet."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            invalid = sorted(set(sequence) - CLEAN_ALPHABET)
            if invalid:
                raise ValueError(
                    f"sequences[{index}]: invalid character(s) {invalid}; expected uppercase amino acids "
                    f"from {''.join(sorted(CLEAN_ALPHABET))}"
                )
        return sequences


class CLEANPredictConfig(BaseConfig):
    """Configuration for CLEAN EC number prediction.

    Attributes:
        model_checkpoint (Literal["split100", "split70"]): Pretrained CLEAN model. ``split100``
            was trained on all Swiss-Prot enzymes clustered at 100% identity (upstream's
            default); ``split70`` on the 70%-identity clustering.
        ec_calling (Literal["max_separation", "p_value"]): How EC numbers are called from the
            ranked cluster-center distances. ``max_separation`` is upstream's recommended,
            parameter-free method; ``p_value`` keeps every candidate whose distance ranks below
            ``p_value`` against a background of random training proteins.
        p_value (float): Significance threshold for ``p_value`` calling. Ignored otherwise.
        nk_random (int): Background size for ``p_value`` calling, in thousands of training
            proteins. Ignored otherwise.
        device (str): Device to run ESM-1b and the CLEAN projection on.
    """

    model_checkpoint: Literal["split100", "split70"] = ConfigField(
        title="Model Checkpoint",
        default="split100",
        description="Pretrained CLEAN model: 'split100' (upstream default) or 'split70'",
        reload_on_change=True,
    )
    ec_calling: Literal["max_separation", "p_value"] = ConfigField(
        title="EC Calling",
        default="max_separation",
        description="EC calling method: 'max_separation' (upstream default) or 'p_value'",
    )
    p_value: float = ConfigField(
        title="P-value",
        default=1e-5,
        gt=0.0,
        le=1.0,
        description="Background-rank threshold for 'p_value' calling; higher calls more ECs",
    )
    nk_random: int = ConfigField(
        title="Background Size (thousands)",
        default=20,
        ge=1,
        description="Random training proteins, in thousands, forming the 'p_value' background",
    )
    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run ESM-1b and the CLEAN projection on",
        include_in_key=False,
    )


class ECCandidate(BaseModel):
    """One EC number with its distance to the query in CLEAN's embedding space.

    Attributes:
        ec_number (str): Four-level EC number, such as ``1.1.1.1``. Some training labels are
            partial, such as ``3.2.1.-``.
        distance (float): Euclidean distance from the query to the EC cluster center. Lower
            means more similar.
        confidence (float): Upstream's GMM-ensemble probability that ``distance`` belongs to a
            true annotation, in ``[0, 1]``.
    """

    model_config = ConfigDict(extra="forbid")

    ec_number: str = Field(title="EC Number", description="EC number of the training cluster")
    distance: float = Field(title="Distance", description="Distance to the EC cluster center; lower is closer")
    confidence: float = Field(
        title="Confidence",
        description="GMM-ensemble probability that this distance is a true annotation",
    )


class CLEANPrediction(Metrics):
    """CLEAN's EC calls and nearest candidates for one sequence.

    Metrics documented in ``metric_spec``:
        top_ec_distance (float): Distance to the nearest EC cluster center. Always present.
        top_ec_confidence (float): GMM confidence of the nearest EC. Always present.
        num_predicted_ecs (int): Number of EC numbers called. Always present.

    Attributes:
        sequence (str): The annotated sequence.
        predicted_ecs (list[ECCandidate]): EC numbers called by ``ec_calling``, nearest first.
            Always holds at least the nearest EC.
        nearest_ecs (list[ECCandidate]): The 10 nearest EC cluster centers, nearest first,
            whether or not they were called.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "top_ec_distance": {
            "description": "Distance to the nearest EC cluster center in CLEAN's embedding space.",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": None,
            "better_values_are": "lower",
        },
        "top_ec_confidence": {
            "description": "GMM-ensemble confidence that the nearest EC is a true annotation.",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "num_predicted_ecs": {
            "description": "Number of EC numbers called for the sequence.",
            "availability": "always",
            "type": "int",
            "min": 1,
            "max": 10,
            "better_values_are": "context-dependent",
        },
    }
    primary_metric: str | None = Field(
        default="top_ec_confidence",
        title="Primary Metric",
        description="Headline metric for ranking; defaults to top_ec_confidence",
    )

    sequence: str = Field(title="Sequence", description="The annotated protein sequence")
    predicted_ecs: list[ECCandidate] = Field(
        title="Predicted ECs",
        description="EC numbers called by the configured method, nearest first",
    )
    nearest_ecs: list[ECCandidate] = Field(
        title="Nearest ECs",
        description="The 10 nearest EC cluster centers, nearest first",
    )

    @property
    def top_ec(self) -> str:
        """The nearest EC number."""
        return self.predicted_ecs[0].ec_number


class CLEANPredictOutput(BaseToolOutput):
    """Output from CLEAN EC number prediction.

    Attributes:
        predictions (list[CLEANPrediction]): One entry per input sequence, index-aligned with
            ``inputs.sequences``.
    """

    predictions: list[CLEANPrediction] = Field(
        title="Predictions",
        description="One entry per input sequence, index-aligned with the inputs",
    )

    def __len__(self) -> int:
        """Number of sequences annotated."""
        return len(self.predictions)

    def __getitem__(self, index: int) -> CLEANPrediction:
        """Get one sequence's prediction by index."""
        return self.predictions[index]

    @property
    def output_format_options(self) -> list[str]:
        """Valid file formats for exporting the predictions."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export file format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write one row per called EC (``csv``) or the full output (``json``) to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sequence_index", "rank", "ec_number", "distance", "confidence"])
            for index, prediction in enumerate(self.predictions):
                for rank, call in enumerate(prediction.predicted_ecs, start=1):
                    writer.writerow([index, rank, call.ec_number, call.distance, call.confidence])


def example_input() -> CLEANPredictInput:
    """Two enzymes from CLEAN's New-392 benchmark: E0VIU9 (EC 2.3.2.31) and B1VB82 (EC 2.7.1.177)."""
    return CLEANPredictInput(
        sequences=[
            "MSILEWFWNILCGMAQYLTFSKNLTNDNLVNIYVKSNVGGTISVNLDPKSDIKNVKELVAPKLGLEPDDVKIIFAGKELLDSTVIEVLDFFSDILHAVKVNKKIKNVI"
            "PDKPLCETLEELHQLNDQKNVESIEESNLKNEGKNKAHFFIYCANPCKKINTGKLRVCCSECKHGAFTVDTDPQSWADVLDKNKITGVCNNVGCEGLYAKFYFKCASH"
            "PSQGENDTAVPLNLIKRNHKKIPCLACTDICDPVLVFSCDNRHVTCLECFKNYCGSRLKDRQFLSHPDFGYTLPCPAGCSNSFIEEVHHFRLLTDAQYEQYHRFATEE"
            "FILQAGGVLCPQPGCGQGILIDQNCNRVQCSCGYVFCGKCLEGFHLGECLNPTDVPFLSQNCDYPLDPEKLEKARWDEASSTVIKVLTKPCPKCRTSTERAGGCMHMI"
            "CTRANCGFHWCWVCQGPWERDCMASHWFG",
            "MAVAQCPASCGELIQGWILGSEKLVSCPVEWYSTVEVTSGSPLTDERPLSRAMVDRLLQHWQYPAHLSQDIRIDVQSTIPIAKGMASSTADIAATAIAAAHYLGHQLD"
            "EPTLAQLCVSLEPTDSTVFRKLTLFDHNNASTQIGCEAQPQLDLLVLESPETLRTADYHRIPRHSGLQAGAAALQRAWEKVQEACISQNPYRLGEAATLSAIASQLLL"
            "PKPDFDSLLALVEECDLYGVNVAHSGSVVGLMLDRNRHDVDYIKWMLTQKKLTIHWPEQHLLRMVTGGVELQ",
        ]
    )


@tool(
    key="clean-predict",
    label="CLEAN EC Prediction",
    category="protein_property",
    input_class=CLEANPredictInput,
    config_class=CLEANPredictConfig,
    output_class=CLEANPredictOutput,
    description="Predict enzyme commission (EC) numbers from protein sequence with CLEAN",
    metrics_class=CLEANPrediction,
    example_input=example_input,
    uses_gpu=True,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    max_chunk_size=256,
)
def run_clean_predict(
    inputs: CLEANPredictInput,
    config: CLEANPredictConfig,
    instance: Any = None,
) -> CLEANPredictOutput:
    """Predict EC numbers for protein sequences with CLEAN.

    Each sequence is embedded with ESM-1b (mean of layer 33), projected by the pretrained CLEAN
    network, and compared with the cluster center of every EC number in the training set.
    ``ec_calling`` then decides how many of the nearest ECs are called. Results do not depend on
    which other sequences share the batch.

    Args:
        inputs (CLEANPredictInput): Protein sequences to annotate.
        config (CLEANPredictConfig): Checkpoint, calling method, and device.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        CLEANPredictOutput: One prediction per input sequence, index-aligned with
            ``inputs.sequences``.

    Example:
        >>> out = run_clean_predict(example_input(), CLEANPredictConfig())
        >>> out.predictions[0].top_ec
        '2.3.2.31'
    """
    logger.debug("Using local venv for CLEAN EC prediction")
    truncated = sum(len(sequence) > CLEAN_MAX_RESIDUES for sequence in inputs.sequences)
    if truncated:
        logger.warning(
            "%d sequence(s) exceed %d residues; CLEAN embeds only the first %d, as upstream does",
            truncated,
            CLEAN_MAX_RESIDUES,
            CLEAN_MAX_RESIDUES,
        )
    input_data = {
        "operation": "predict",
        "sequences": inputs.sequences,
        "model_checkpoint": config.model_checkpoint,
        "ec_calling": config.ec_calling,
        "p_value": config.p_value,
        "nk_random": config.nk_random,
        "device": config.device,
        "verbose": config.verbose,
    }

    output_data = ToolInstance.dispatch("clean", input_data, instance=instance, config=config)

    predictions = []
    for sequence, record in zip(inputs.sequences, output_data["predictions"], strict=True):
        called = [ECCandidate(**call) for call in record["predicted_ecs"]]
        predictions.append(
            CLEANPrediction(
                sequence=sequence,
                predicted_ecs=called,
                nearest_ecs=[ECCandidate(**call) for call in record["nearest_ecs"]],
                top_ec_distance=called[0].distance,
                top_ec_confidence=called[0].confidence,
                num_predicted_ecs=len(called),
            )
        )

    return CLEANPredictOutput(
        predictions=predictions,
        metadata={
            "num_sequences": len(inputs.sequences),
            "model_checkpoint": config.model_checkpoint,
            "ec_calling": config.ec_calling,
            "p_value": config.p_value if config.ec_calling == "p_value" else None,
            "nk_random": config.nk_random if config.ec_calling == "p_value" else None,
        },
    )
