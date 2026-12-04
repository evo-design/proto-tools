"""SignalP 6.0 signal peptide prediction for protein sequences."""

import logging
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    InputField,
    ToolInstance,
)
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# SignalP 6.0 tokenizes these residue letters (utils.TOKENIZER_VOCAB). Anything else would be
# read silently as X, so it is rejected here instead.
_SIGNALP_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYXUBZO")

# The traced models have a fixed 70-residue window; SignalP reads only the N-terminal 70 residues.
SIGNALP_WINDOW = 70

SignalPType = Literal["OTHER", "SP", "LIPO", "TAT", "TATLIPO", "PILIN"]

# Column order of SignalP's global class probabilities, and the subset reported for eukarya.
_ALL_TYPES: tuple[SignalPType, ...] = ("OTHER", "SP", "LIPO", "TAT", "TATLIPO", "PILIN")
_EUKARYA_TYPES: tuple[SignalPType, ...] = ("OTHER", "SP")


class SignalP6Input(BaseToolInput):
    """Input for SignalP 6.0 signal peptide prediction.

    Attributes:
        sequences (list[str]): Protein sequences, N-terminus first. Only the first 70 residues
            are read by the model. A single string is normalized to a one-element list.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="Protein sequences (N-terminus first); only the first 70 residues are read.",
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
        """Require non-empty, uppercase sequences in SignalP's residue alphabet."""
        if not sequences:
            raise ValueError("sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            if not sequence:
                raise ValueError(f"sequences[{index}]: cannot be empty")
            offenders = sorted(set(sequence) - _SIGNALP_ALPHABET)
            if offenders:
                position = next(i for i, aa in enumerate(sequence, start=1) if aa not in _SIGNALP_ALPHABET)
                raise ValueError(
                    f"sequences[{index}]: invalid character(s) {offenders} starting at position {position}. "
                    "Use uppercase one-letter amino acid codes (X for unknown)."
                )
        return sequences


class SignalP6Config(BaseConfig):
    """Configuration for SignalP 6.0 signal peptide prediction.

    Attributes:
        organism (Literal["other", "eukarya"]): Organism group of the sequences. ``eukarya``
            restricts predictions to Sec/SPI and reports only ``OTHER`` and ``SP``
            probabilities. ``other`` covers archaea, Gram-positive and Gram-negative bacteria.
        mode (Literal["fast", "slow", "slow-sequential"]): Which SignalP 6.0 model runs.
            ``fast`` is the distilled model. ``slow`` and ``slow-sequential`` run the full
            ensemble and need its weights in the staged install.
        batch_size (int): Sequences per forward pass. Affects speed and memory, not results.
    """

    organism: Literal["other", "eukarya"] = ConfigField(
        title="Organism Group",
        default="other",
        description="Organism group: 'eukarya' limits predictions to Sec/SPI; 'other' for prokaryotes.",
    )
    mode: Literal["fast", "slow", "slow-sequential"] = ConfigField(
        title="Model Mode",
        default="fast",
        reload_on_change=True,
        description="SignalP model: 'fast' (distilled) or the full ensemble ('slow', 'slow-sequential').",
    )
    batch_size: int = ConfigField(
        title="Batch Size",
        default=10,
        ge=1,
        include_in_key=False,
        description="Sequences per forward pass; changes speed and memory, not predictions.",
    )


class SignalP6Prediction(Metrics):
    """SignalP 6.0 prediction for one sequence.

    Metrics documented in ``metric_spec``:
        signal_peptide_probability (float): Probability of any signal peptide type, that is,
            one minus the ``OTHER`` probability. Always present. Range ``[0, 1]``.

    Attributes:
        prediction (SignalPType): Most probable type: ``OTHER`` (no signal peptide), ``SP``
            (Sec/SPI), ``LIPO`` (Sec/SPII), ``TAT`` (Tat/SPI), ``TATLIPO`` (Tat/SPII) or
            ``PILIN`` (Sec/SPIII).
        probabilities (dict[str, float]): Probability per type. Only ``OTHER`` and ``SP``
            are reported for ``organism='eukarya'``.
        cleavage_site (int | None): Last residue of the signal peptide (1-indexed). Signal
            peptidase cleaves between this residue and the next. None when no signal peptide
            is predicted.
        cleavage_site_probability (float | None): Model probability at the predicted cleavage
            site. None when no signal peptide is predicted.
        primary_metric (str | None): Headline metric used to rank results.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "signal_peptide_probability": {
            "description": "Probability of any signal peptide type (1 - P(OTHER)).",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "unit": None,
            "better_values_are": "context-dependent",
        },
    }
    primary_metric: str | None = Field(
        default="signal_peptide_probability",
        title="Primary Metric",
        description="Headline metric used to rank results.",
    )
    prediction: SignalPType = Field(title="Prediction", description="Most probable signal peptide type.")
    probabilities: dict[str, float] = Field(
        title="Type Probabilities",
        description="Probability per signal peptide type; OTHER and SP only for eukarya.",
    )
    cleavage_site: int | None = Field(
        default=None,
        title="Cleavage Site",
        description="Last signal peptide residue (1-indexed); cleavage follows it. None if no SP.",
    )
    cleavage_site_probability: float | None = Field(
        default=None,
        title="Cleavage Site Probability",
        description="Model probability at the predicted cleavage site; None if no SP.",
    )


class SignalP6Output(BaseToolOutput):
    """Output from SignalP 6.0 signal peptide prediction.

    Attributes:
        predictions (list[SignalP6Prediction]): One prediction per input sequence, index-aligned
            with ``inputs.sequences``.
        signalp_version (str | None): Version of the staged SignalP 6.0 package.
    """

    predictions: list[SignalP6Prediction] = Field(
        title="Predictions",
        description="One prediction per input sequence, index-aligned with the inputs.",
    )
    signalp_version: str | None = Field(
        default=None,
        title="SignalP Version",
        description="Version of the staged SignalP 6.0 package that produced the predictions.",
    )

    def __len__(self) -> int:
        """Number of sequences predicted."""
        return len(self.predictions)

    def __getitem__(self, index: int) -> SignalP6Prediction:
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
        """Write one row per sequence to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        columns = [
            "index",
            "prediction",
            "signal_peptide_probability",
            *(f"p_{name}" for name in _ALL_TYPES),
            "cleavage_site",
            "cleavage_site_probability",
        ]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for index, prediction in enumerate(self.predictions):
                row: dict[str, Any] = {
                    "index": index,
                    "prediction": prediction.prediction,
                    "signal_peptide_probability": prediction["signal_peptide_probability"],
                    "cleavage_site": prediction.cleavage_site,
                    "cleavage_site_probability": prediction.cleavage_site_probability,
                }
                for name in _ALL_TYPES:
                    row[f"p_{name}"] = prediction.probabilities.get(name)
                writer.writerow(row)


def prediction_from_record(record: dict[str, Any], organism: str) -> SignalP6Prediction:
    """Build one prediction from a worker record of raw SignalP outputs.

    Args:
        record (dict[str, Any]): ``global_probs`` (six class probabilities in SignalP's column
            order, already merged into Sec/SPI for eukarya), ``cleavage_site`` (1-indexed last
            signal peptide residue, or -1) and ``cleavage_site_probability``.
        organism (str): The configured organism group.

    Returns:
        SignalP6Prediction: The typed prediction, with the label taken as SignalP does, from
            the argmax over the reported types.
    """
    types = _EUKARYA_TYPES if organism == "eukarya" else _ALL_TYPES
    probs = [float(p) for p in record["global_probs"][: len(types)]]
    probabilities: dict[str, float] = dict(zip(types, probs, strict=True))
    # SignalP takes the first maximum (np.argmax), so ties resolve to the earlier column.
    label = types[max(range(len(types)), key=lambda i: (probs[i], -i))]
    site = int(record["cleavage_site"])
    has_site = site != -1
    return SignalP6Prediction(
        prediction=label,
        probabilities=probabilities,
        cleavage_site=site if has_site else None,
        cleavage_site_probability=float(record["cleavage_site_probability"]) if has_site else None,
        signal_peptide_probability=1.0 - probabilities["OTHER"],
    )


def example_input() -> SignalP6Input:
    """Minimal valid input for testing and examples."""
    return SignalP6Input(
        sequences=[
            # Human preproinsulin (UniProt P01308): Sec/SPI signal peptide, cleaved after residue 24.
            "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN",
            # Human ubiquitin (UniProt P0CG47, first chain): cytosolic, no signal peptide.
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        ]
    )


@tool(
    key="signalp6-predict",
    local_only=(
        "signalp6-predict requires a locally staged SignalP 6.0 package, whose DTU academic license "
        "forbids transferring it to a remote worker. Run locally with device='cpu'."
    ),
    label="SignalP 6.0",
    category="protein_property",
    input_class=SignalP6Input,
    config_class=SignalP6Config,
    output_class=SignalP6Output,
    description="Predict signal peptide type and cleavage site of proteins with SignalP 6.0",
    metrics_class=SignalP6Prediction,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["sequences"],
    iterable_output_field="predictions",
    # A forward pass over the 70-residue window is cheap, so one execution takes a large chunk.
    max_chunk_size=256,
)
def run_signalp6_predict(
    inputs: SignalP6Input,
    config: SignalP6Config,
    instance: Any = None,
) -> SignalP6Output:
    """Predict signal peptides with SignalP 6.0.

    The model reads the N-terminal 70 residues of each sequence and predicts one of six types
    (no signal peptide, Sec/SPI, Sec/SPII, Tat/SPI, Tat/SPII, Sec/SPIII) together with the
    cleavage site. This runs the same post-processing as the ``signalp6`` command line,
    including resolving conflicts between the Viterbi path and the marginal probabilities.

    Args:
        inputs (SignalP6Input): Protein sequences to predict.
        config (SignalP6Config): Organism group, model mode, and batch size.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        SignalP6Output: One prediction per input sequence, index-aligned with ``inputs.sequences``.

    Example:
        >>> out = run_signalp6_predict(example_input(), SignalP6Config(organism="eukarya"))
        >>> out.predictions[0].prediction, out.predictions[0].cleavage_site
        ('SP', 24)
    """
    logger.debug("Using local venv for signalp6 prediction")
    input_data = {
        "operation": "predict",
        "sequences": inputs.sequences,
        "organism": config.organism,
        "mode": config.mode,
        "batch_size": config.batch_size,
        "device": "cpu",
    }

    output_data = ToolInstance.dispatch("signalp6", input_data, instance=instance, config=config)

    records = output_data["records"]
    if len(records) != len(inputs.sequences):
        raise ValueError(f"SignalP returned {len(records)} predictions for {len(inputs.sequences)} sequences")
    predictions = [prediction_from_record(record, config.organism) for record in records]

    return SignalP6Output(
        predictions=predictions,
        signalp_version=output_data["version"],
        metadata={
            "num_sequences": len(inputs.sequences),
            "organism": config.organism,
            "mode": config.mode,
            "signalp_version": output_data["version"],
        },
    )
