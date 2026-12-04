"""NetSolP-1.0 prediction of protein solubility and usability in E. coli."""

import logging
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# NetSolP tokenizes with the ESM alphabet, which also has tokens for these ambiguous and rare residues.
_ALLOWED_RESIDUES = frozenset(PROTEIN_AMINO_ACIDS + "XBZUO")

# predict.py keeps only the first 1022 residues, the ESM-1b context minus the BOS and EOS tokens.
MAX_RESIDUES = 1022

_MAX_CHUNK_SIZE = 256


class NetSolPPredictInput(BaseToolInput):
    """Input for NetSolP solubility and usability prediction.

    Attributes:
        sequences (list[str]): Protein sequences in uppercase one-letter code. A single string is
            normalized to a one-element list. Residues past position 1022 are ignored, as upstream.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences (uppercase one-letter code); residues past 1022 are ignored.",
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
        """Require non-empty sequences drawn from the ESM protein alphabet."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            offenders = sorted(set(sequence) - _ALLOWED_RESIDUES)
            if offenders:
                raise ValueError(
                    f"sequences[{index}]: invalid character(s) {offenders}; use uppercase one-letter amino acid "
                    "codes (the 20 canonical residues plus X, B, Z, U, O)"
                )
        return sequences


class NetSolPPredictConfig(BaseConfig):
    """Configuration for NetSolP prediction.

    Attributes:
        model_type (Literal["distilled", "esm1b", "esm12", "both"]): Which NetSolP model to run. ``distilled`` is NetSolP-D, the single distilled
            ESM-1b model (the default here for speed; upstream ``predict.py`` defaults to ``esm1b``).
            ``esm1b`` and ``esm12`` are the 5-fold ensembles of the full models, and ``both`` averages
            them per fold.
        prediction_type (Literal["solubility", "usability", "both"]): Predict ``solubility``, ``usability`` or ``both``.
        netsolp_dir (str | None): Path to a local NetSolP-1.0 install root, the directory holding
            ``models/``. Overrides ``$NETSOLP_HOME`` and the managed cache.
    """

    model_type: Literal["distilled", "esm1b", "esm12", "both"] = ConfigField(
        default="distilled",
        title="Model Type",
        description="distilled NetSolP-D (fast; upstream defaults to esm1b), the esm1b or esm12 ensemble, or both.",
    )
    prediction_type: Literal["solubility", "usability", "both"] = ConfigField(
        default="solubility",
        title="Prediction Type",
        description="Predict solubility, usability, or both.",
    )
    netsolp_dir: str | None = ConfigField(
        default=None,
        title="NetSolP Directory",
        description="Local NetSolP-1.0 install root (holds models/); overrides $NETSOLP_HOME and the cache.",
    )


class NetSolPMetrics(Metrics):
    """Per-sequence NetSolP predictions.

    Metrics documented in ``metric_spec``:
        solubility (float): Predicted probability that the protein is soluble when expressed in
            E. coli. Present when ``prediction_type`` is ``solubility`` or ``both``.
        usability (float): Predicted probability that the protein is usable, meaning expressed
            and soluble enough for downstream work. Present when ``prediction_type`` is
            ``usability`` or ``both``.

    Attributes:
        sequence_length (int): Length of the input sequence.
        truncated (bool): Whether the sequence was longer than 1022 residues and only its first
            1022 residues were scored.
        solubility_per_fold (list[float] | None): Each of the five fold models' solubility
            probability, averaged into ``solubility``. ``None`` for the distilled model.
        usability_per_fold (list[float] | None): Each of the five fold models' usability
            probability, averaged into ``usability``. ``None`` for the distilled model.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "solubility": {
            "description": "Predicted probability of solubility in E. coli.",
            "availability": "prediction_type solubility or both",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "usability": {
            "description": "Predicted probability that the protein is usable (expressed and soluble).",
            "availability": "prediction_type usability or both",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
    }
    primary_metric: str | None = Field(
        default="solubility",
        title="Primary Metric",
        description="Headline metric: solubility, or usability when only usability is predicted.",
    )
    sequence_length: int = Field(title="Sequence Length", description="Length of the input sequence.")
    truncated: bool = Field(
        title="Truncated",
        description="True when only the first 1022 residues were scored.",
    )
    solubility_per_fold: list[float] | None = Field(
        default=None,
        title="Solubility Per Fold",
        description="Five fold-model solubility probabilities; None for the distilled model.",
    )
    usability_per_fold: list[float] | None = Field(
        default=None,
        title="Usability Per Fold",
        description="Five fold-model usability probabilities; None for the distilled model.",
    )


class NetSolPPredictOutput(BaseToolOutput):
    """Output from NetSolP prediction.

    Attributes:
        results (list[NetSolPMetrics]): One prediction per input sequence, index-aligned with
            ``inputs.sequences``.
    """

    results: list[NetSolPMetrics] = Field(
        title="Results",
        description="One prediction per input sequence, index-aligned with the inputs.",
    )

    def __len__(self) -> int:
        """Number of sequences scored."""
        return len(self.results)

    def __getitem__(self, index: int) -> NetSolPMetrics:
        """Get one sequence's prediction by index."""
        return self.results[index]

    @property
    def output_format_options(self) -> list[str]:
        """Valid file formats for exporting the predictions."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export file format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write one row per sequence to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        columns = ["index", "sequence_length", "truncated", "solubility", "usability"]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for index, result in enumerate(self.results):
                writer.writerow(
                    {
                        "index": index,
                        "sequence_length": result.sequence_length,
                        "truncated": result.truncated,
                        "solubility": result.get("solubility"),
                        "usability": result.get("usability"),
                    }
                )


def example_input() -> NetSolPPredictInput:
    """Minimal valid input for testing and examples."""
    # Human leptin and SIV integrase, two of the sequences in NetSolP's own test FASTA.
    return NetSolPPredictInput(
        sequences=[
            "VPIQKVQDDTKTLIKTIVTRINDISHTQSVSSKQKVTGLDFIPGLHPILTLSKMDQTLAVYQQILTSMPSRNVIQISNDLENLRDLLHVLAFSKSCHLPWASGLETLDSLGGVLEASGYSTEVVALSRLQGSLQDMLWQLDLSPGC",
            "IHGQVNSDLGTWQMDCTHLEGKIVIVAVHVASGFIEAEVIPQETGRQTALFLLKLASRWPITHLHTDNGANFASQEVKMVAWWAGIEHTFGVPYNPQSQGVVEAMNHHLKNQIDRIREQANSVETIVLMAVHCMNFKRRGGIGDMTPAERLINMITTEQEIQFQ",
        ]
    )


@tool(
    key="netsolp-predict",
    local_only=(
        "netsolp-predict requires a NetSolP-1.0 install staged by hand on the local machine, which a "
        "remote worker does not have. Run locally with device='cpu'."
    ),
    label="NetSolP Solubility Prediction",
    category="protein_property",
    input_class=NetSolPPredictInput,
    config_class=NetSolPPredictConfig,
    output_class=NetSolPPredictOutput,
    description="Predict protein solubility and usability in E. coli with NetSolP-1.0",
    metrics_class=NetSolPMetrics,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=_MAX_CHUNK_SIZE,
)
def run_netsolp_predict(
    inputs: NetSolPPredictInput,
    config: NetSolPPredictConfig,
    instance: Any = None,
) -> NetSolPPredictOutput:
    """Predict E. coli solubility and usability for protein sequences with NetSolP-1.0.

    NetSolP runs ESM-based networks exported to quantized ONNX on CPU. The fold ensembles average
    raw model outputs across model types within a fold, apply a sigmoid, then average the five
    fold probabilities, exactly as upstream ``predict.py`` does.

    Args:
        inputs (NetSolPPredictInput): Protein sequences to score.
        config (NetSolPPredictConfig): Model choice, prediction type and install location.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        NetSolPPredictOutput: One prediction per input sequence, index-aligned with
            ``inputs.sequences``.

    Example:
        >>> out = run_netsolp_predict(example_input(), NetSolPPredictConfig())
        >>> 0.0 <= out.results[0].solubility <= 1.0
        True
    """
    logger.debug("Using local venv for NetSolP prediction")
    input_data = {
        "operation": "predict",
        "sequences": inputs.sequences,
        "model_type": config.model_type,
        "prediction_type": config.prediction_type,
        "netsolp_dir": config.netsolp_dir,
        "device": "cpu",
    }
    output_data = ToolInstance.dispatch("netsolp", input_data, instance=instance, config=config)

    primary = "usability" if config.prediction_type == "usability" else "solubility"
    results = []
    for sequence, record in zip(inputs.sequences, output_data["records"], strict=True):
        # Only the requested targets become metric extras, so an unrequested one is absent rather than None.
        values: dict[str, Any] = {target: record[target] for target in ("solubility", "usability") if target in record}
        results.append(
            NetSolPMetrics(
                primary_metric=primary,
                sequence_length=len(sequence),
                truncated=len(sequence) > MAX_RESIDUES,
                solubility_per_fold=record.get("solubility_per_fold"),
                usability_per_fold=record.get("usability_per_fold"),
                **values,
            )
        )

    return NetSolPPredictOutput(
        results=results,
        metadata={
            "num_sequences": len(inputs.sequences),
            "model_type": config.model_type,
            "prediction_type": config.prediction_type,
        },
    )
