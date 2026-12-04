"""Shared input, config, and output models for the Infernal cmscan and cmsearch tools."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.device import RemoteDevice

# Bundled covariance-model databases that ``standalone/setup.sh`` provisions.
BUNDLED_CM_DATABASES = ("rfam",)

_NUCLEOTIDE_ALPHABET = frozenset("ACGTURYSWKMBDHVN")


# ============================================================================
# Data Models
# ============================================================================
class InfernalHit(BaseModel):
    """One covariance-model hit, read from an Infernal ``--tblout`` row.

    Attributes:
        model_name (str): Name of the covariance model (Rfam family ID, e.g. ``tRNA``).
        model_accession (str | None): Model accession (e.g. ``RF00005``), None if the CM has none.
        sequence_id (str): ID of the input sequence the hit lies on.
        model_from (int): First model position aligned, 1-indexed.
        model_to (int): Last model position aligned, 1-indexed, inclusive.
        seq_from (int): Hit start on the input sequence, 1-indexed. Greater than
            ``seq_to`` on the minus strand, as Infernal reports it.
        seq_to (int): Hit end on the input sequence, 1-indexed, inclusive.
        strand (Literal['+', '-']): Strand of the hit.
        truncated (str): Truncation status: ``no``, ``5'``, ``3'`` or ``5'&3'``.
        pipeline_pass (int): Pipeline pass that found the hit (1-4).
        gc (float): GC fraction of the hit region.
        bias (float): Bit-score correction for biased composition.
        score (float): Bit score.
        evalue (float): E-value.
        included (bool): Whether the hit passes the inclusion threshold (``!`` in Infernal output).
        description (str | None): Model description, None if absent.
    """

    model_name: str = Field(title="Model Name", description="Covariance model name, e.g. the Rfam family ID")
    model_accession: str | None = Field(
        default=None, title="Model Accession", description="Model accession, e.g. RF00005"
    )
    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence carrying the hit")
    model_from: int = Field(title="Model From", description="First aligned model position, 1-indexed")
    model_to: int = Field(title="Model To", description="Last aligned model position, 1-indexed inclusive")
    seq_from: int = Field(
        title="Sequence From", description="Hit start on the sequence, 1-indexed; > seq_to on minus strand"
    )
    seq_to: int = Field(title="Sequence To", description="Hit end on the sequence, 1-indexed inclusive")
    strand: Literal["+", "-"] = Field(title="Strand", description="Strand of the hit")
    truncated: str = Field(title="Truncated", description="Truncation status: no, 5', 3' or 5'&3'")
    pipeline_pass: int = Field(title="Pipeline Pass", description="Infernal pipeline pass that found the hit")
    gc: float = Field(title="GC Fraction", description="GC fraction of the hit region")
    bias: float = Field(title="Bias", description="Bit-score correction for biased composition")
    score: float = Field(title="Bit Score", description="Hit bit score")
    evalue: float = Field(title="E-value", description="Hit E-value")
    included: bool = Field(title="Included", description="Whether the hit passes the inclusion threshold")
    description: str | None = Field(default=None, title="Description", description="Model description")


class InfernalSequenceResult(BaseModel):
    """Infernal hits for one input sequence, best hit first.

    Attributes:
        sequence_id (str): ID of the input sequence.
        hits (list[InfernalHit]): Hits on this sequence, sorted by E-value.
    """

    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence")
    hits: list[InfernalHit] = Field(
        default_factory=list, title="Hits", description="Covariance-model hits on this sequence, best first"
    )

    @property
    def top_hit(self) -> InfernalHit | None:
        """The lowest-E-value hit, or None when the sequence has no hits."""
        return self.hits[0] if self.hits else None

    @property
    def num_hits(self) -> int:
        """Number of reported hits."""
        return len(self.hits)


# Input:
class InfernalInput(BaseToolInput):
    """Input for Infernal searches.

    Attributes:
        sequences (list[str]): DNA or RNA sequences, labeled positionally
            (``seq_0``, ``seq_1``, ...). IUPAC codes are accepted; ``U`` is read as ``T``.
    """

    sequences: list[str] = InputField(title="Sequences", description="DNA or RNA sequences to annotate")

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_sequences(cls, value: Any) -> Any:
        """Wrap a single sequence in a list, uppercase, and check the nucleotide alphabet."""
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return value
        cleaned = []
        for i, raw in enumerate(value):
            if not isinstance(raw, str):
                return value
            seq = "".join(raw.split()).upper()
            if not seq:
                raise ValueError(f"sequence {i} is empty")
            bad = set(seq) - _NUCLEOTIDE_ALPHABET
            if bad:
                raise ValueError(f"sequence {i} has non-nucleotide characters: {''.join(sorted(bad))}")
            cleaned.append(seq)
        return cleaned


# Output:
class InfernalOutput(BaseToolOutput):
    """Output of an Infernal search.

    Attributes:
        results (list[InfernalSequenceResult]): One entry per input sequence, in input order.
    """

    results: list[InfernalSequenceResult] = Field(
        default_factory=list, title="Results", description="Per-sequence hits, in input order"
    )

    @property
    def num_hits(self) -> int:
        """Total number of hits across all sequences."""
        return sum(r.num_hits for r in self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        import pandas as pd

        path = Path(export_path).with_suffix(f".{file_format}")
        columns = list(InfernalHit.model_fields)
        rows = [hit.model_dump() for result in self.results for hit in result.hits]
        df = pd.DataFrame(rows, columns=columns)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class InfernalConfig(BaseConfig):
    """Search settings shared by ``infernal-cmscan`` and ``infernal-cmsearch``.

    Attributes:
        cm_database (str): ``"rfam"`` (Rfam 15.1, provisioned by setup) or a path to a CM file.
        evalue_threshold (float): Report hits with E-value at most this (``-E``). Default 10.
        score_threshold (float | None): Report hits with bit score at least this (``-T``),
            replacing the E-value threshold. Default None.
        inclusion_evalue_threshold (float): E-value for marking a hit included (``--incE``). Default 0.01.
        bit_cutoffs (Literal['gathering', 'noise', 'trusted'] | None): Use each model's stored
            GA/NC/TC bit-score cutoffs (``--cut_ga``/``--cut_nc``/``--cut_tc``) for reporting
            and inclusion, in place of the thresholds above. Default None.
        pipeline (Literal['default', 'rfam', 'mid', 'max', 'nohmm', 'hmmonly']): Filter pipeline
            preset (``--rfam``, ``--mid``, ``--max``, ``--nohmm``, ``--hmmonly``). Default ``default``.
        nohmmonly (bool): Use the CM pipeline even for models without structure (``--nohmmonly``).
        strand (Literal['both', 'top', 'bottom']): Strands to search (``--toponly``/``--bottomonly``).
        z_value (float | None): Search-space size in Mb for E-values (``-Z``). Default None.
        num_threads (int): Worker threads (``--cpu``); 0 uses every CPU the process may run on.
    """

    cm_database: str = ConfigField(
        title="CM Database",
        default="rfam",
        description="'rfam' (bundled Rfam 15.1 CMs) or a path to a covariance model file",
    )
    evalue_threshold: float = ConfigField(
        title="E-value Threshold", default=10.0, gt=0, description="Report hits with E-value <= this (-E)"
    )
    score_threshold: float | None = ConfigField(
        title="Score Threshold",
        default=None,
        description="Report hits with bit score >= this (-T); overrides the E-value threshold",
    )
    inclusion_evalue_threshold: float = ConfigField(
        title="Inclusion E-value", default=0.01, gt=0, description="E-value at or below which a hit is included"
    )
    bit_cutoffs: Literal["gathering", "noise", "trusted"] | None = ConfigField(
        title="Model Bit-Score Cutoffs",
        default=None,
        description="Use each model's GA/NC/TC cutoff instead of E-value/score thresholds",
    )
    pipeline: Literal["default", "rfam", "mid", "max", "nohmm", "hmmonly"] = ConfigField(
        title="Pipeline Preset",
        default="default",
        description="Filter preset: rfam/mid are faster, max/nohmm more sensitive, hmmonly skips the CM",
    )
    nohmmonly: bool = ConfigField(
        title="No HMM-only", default=False, description="Use the CM pipeline even for models without structure"
    )
    strand: Literal["both", "top", "bottom"] = ConfigField(
        title="Strand", default="both", description="Search both strands, the top strand only, or the bottom only"
    )
    z_value: float | None = ConfigField(
        title="Search Space (Mb)", default=None, gt=0, description="Search-space size in Mb used for E-values (-Z)"
    )
    num_threads: int = ConfigField(
        title="Threads",
        default=0,
        ge=0,
        include_in_key=False,
        description="Worker threads; 0 uses every CPU available to the process",
    )

    @model_validator(mode="after")
    def _check_pipeline_flags(self) -> "InfernalConfig":
        """Reject flag combinations Infernal refuses at startup."""
        if self.nohmmonly and self.pipeline == "hmmonly":
            raise ValueError("nohmmonly=True cannot be combined with pipeline='hmmonly'")
        if self.bit_cutoffs is not None and self.score_threshold is not None:
            raise ValueError("score_threshold cannot be combined with bit_cutoffs")
        return self

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local CM file is not present on a remote worker."""
        if self.cm_database not in BUNDLED_CM_DATABASES:
            return (
                f"cm_database={self.cm_database!r} is a local file, which a remote worker cannot read. "
                "Use cm_database='rfam', or run locally with device='cpu'."
            )
        return None


def build_dispatch_payload(operation: str, sequences: list[str], config: InfernalConfig) -> dict[str, Any]:
    """Build the worker request for one cmscan or cmsearch call.

    Args:
        operation (str): ``"cmscan"`` or ``"cmsearch"``.
        sequences (list[str]): Validated input sequences.
        config (InfernalConfig): Search settings.

    Returns:
        dict[str, Any]: JSON-serializable request for ``standalone/run.py``.
    """
    cm_database = config.cm_database
    if cm_database not in BUNDLED_CM_DATABASES:
        path = Path(cm_database).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"cm_database {cm_database!r} is neither 'rfam' nor an existing CM file")
        cm_database = str(path.resolve())
    return {
        "device": "cpu",
        "operation": operation,
        "sequences": sequences,
        "sequence_ids": [f"seq_{i}" for i in range(len(sequences))],
        "cm_database": cm_database,
        "evalue_threshold": config.evalue_threshold,
        "score_threshold": config.score_threshold,
        "inclusion_evalue_threshold": config.inclusion_evalue_threshold,
        "bit_cutoffs": config.bit_cutoffs,
        "pipeline": config.pipeline,
        "nohmmonly": config.nohmmonly,
        "strand": config.strand,
        "z_value": config.z_value,
        "num_threads": config.num_threads,
    }


def build_output(output_data: dict[str, Any], config: InfernalConfig) -> InfernalOutput:
    """Convert the worker's response into an :class:`InfernalOutput`.

    Args:
        output_data (dict[str, Any]): Worker response with a ``results`` list.
        config (InfernalConfig): Search settings, recorded in the metadata.

    Returns:
        InfernalOutput: Typed per-sequence results.
    """
    results = [
        InfernalSequenceResult(sequence_id=r["sequence_id"], hits=[InfernalHit(**h) for h in r["hits"]])
        for r in output_data["results"]
    ]
    return InfernalOutput(
        metadata={
            "cm_database": config.cm_database,
            "num_models": output_data.get("num_models"),
            "infernal_version": output_data.get("infernal_version"),
            "evalue_threshold": config.evalue_threshold,
            "bit_cutoffs": config.bit_cutoffs,
            "pipeline": config.pipeline,
        },
        results=results,
    )
