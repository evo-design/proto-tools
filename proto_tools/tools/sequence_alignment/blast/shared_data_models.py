"""Models shared by the online and local BLAST search tools."""

import re
import warnings
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.file_inputs import FASTA_FILES, FileInput

BLAST_PROGRAMS = Literal["blastn", "blastp", "blastx", "tblastn", "tblastx"]
SCORING_MATRICES = Literal[
    "BLOSUM45",
    "BLOSUM50",
    "BLOSUM62",
    "BLOSUM80",
    "BLOSUM90",
    "PAM30",
    "PAM70",
    "PAM250",
]

# Simple heuristic for raw sequence detection: only contains valid
# nucleotide/protein characters plus common whitespace.
_SEQUENCE_CHARS = re.compile(r"^[A-Za-z*\-\s]+$")
# A query is a FASTA file unless it is a valid sequence
_QUERY_FILES = FileInput("query sequence", FASTA_FILES.extensions, lambda text: bool(_SEQUENCE_CHARS.match(text)))
_STANDARD_HIT_FIELDS = (
    "qseqid",
    "sseqid",
    "pident",
    "length",
    "mismatch",
    "gapopen",
    "qstart",
    "qend",
    "sstart",
    "send",
    "evalue",
    "bitscore",
)
_ALIGNMENT_DETAIL_FIELDS = ("qseq", "sseq", "btop")


class BlastHit(BaseModel):
    """A single BLAST alignment hit.

    Represents one query-subject alignment from BLAST tabular output format.

    Attributes:
        qseqid (str): Query sequence ID.
        sseqid (str): Subject sequence ID.
        pident (float): Percentage of identical matches.
        length (int): Alignment length.
        mismatch (int): Number of mismatches.
        gapopen (int): Number of gap openings.
        qstart (int): Start of alignment in query.
        qend (int): End of alignment in query.
        sstart (int): Start of alignment in subject.
        send (int): End of alignment in subject.
        evalue (float): Expect value.
        bitscore (float): Bit score.
        qseq (str | None): Aligned query sequence, including gaps.
        sseq (str | None): Aligned subject sequence, including gaps.
        btop (str | None): BLAST traceback operations encoding mismatches and gaps.
    """

    qseqid: str = Field(title="Query ID", description="Query sequence ID")
    sseqid: str = Field(title="Subject ID", description="Subject sequence ID")
    pident: float = Field(title="Percent Identity", description="Percentage of identical matches")
    length: int = Field(title="Alignment Length", description="Alignment length")
    mismatch: int = Field(title="Mismatch Count", description="Number of mismatches")
    gapopen: int = Field(title="Gap Open Count", description="Number of gap openings")
    qstart: int = Field(title="Query Start", description="1-indexed inclusive start in query")
    qend: int = Field(title="Query End", description="1-indexed inclusive end in query")
    sstart: int = Field(
        title="Subject Start",
        description="1-indexed inclusive subject start (sstart > send means minus strand for nucleotide subjects)",
    )
    send: int = Field(title="Subject End", description="1-indexed inclusive subject end")
    evalue: float = Field(title="E-value", description="Expect value; smaller values are more significant")
    bitscore: float = Field(title="Bit Score", description="Alignment bit score; higher is better")
    qseq: str | None = Field(
        default=None,
        title="Aligned Query Sequence",
        description="Aligned query sequence including gaps, when returned by the backend",
    )
    sseq: str | None = Field(
        default=None,
        title="Aligned Subject Sequence",
        description="Aligned subject sequence including gaps, when returned by the backend",
    )
    btop: str | None = Field(
        default=None,
        title="BLAST Traceback Operations",
        description="BTOP mismatch and gap encoding, when returned by the backend",
    )


class BlastSearchInput(BaseToolInput):
    """Input for a BLAST search.

    The ``query`` field accepts either a raw sequence string or a path to a
    FASTA file. A ``Path`` is always a file. A string of sequence characters is
    a sequence, even if a file by that name exists. Any other string is read as
    a FASTA path, and fails validation if no such file exists.

    Attributes:
        query (str | Path): A raw nucleotide/protein sequence (e.g. ``"ATGCGTAAA"``)
            or a path to a FASTA file; a valid sequence is never read as a path.
        query_type (Literal['sequence', 'fasta_path']): Automatically set to ``"sequence"`` or ``"fasta_path"``
            during validation. Read-only; do not set manually.
    """

    query: str | Path = InputField(
        title="Query",
        description=("Query sequence string or path to a FASTA file containing query sequence(s)"),
    )
    query_type: Literal["sequence", "fasta_path"] = InputField(
        default="sequence",
        title="Query Type",
        description=("Auto-inferred query type: 'sequence' for raw string, 'fasta_path' for a file path."),
    )

    @field_validator("query")
    @classmethod
    def _resolve_query(cls, query: str | Path) -> str:
        """Return a FASTA file query as its absolute path, or check a sequence query's characters."""
        path = _QUERY_FILES.resolve(query)
        if path is not None:
            return str(path.resolve())
        cleaned = str(query).strip()
        if not cleaned:
            raise ValueError("Query sequence cannot be empty")
        if not _SEQUENCE_CHARS.match(cleaned):
            raise ValueError(f"Query is neither a valid sequence nor a path to a FASTA file: {query!r}")
        return str(query)

    @model_validator(mode="after")
    def infer_query_type(self) -> "BlastSearchInput":
        """Set ``query_type`` from the resolved query. A FASTA path is absolute, so it never matches the sequence characters."""
        query_type = "sequence" if _SEQUENCE_CHARS.match(str(self.query).strip()) else "fasta_path"
        object.__setattr__(self, "query_type", query_type)
        return self


class BlastSearchOutput(BaseToolOutput):
    """Output from a BLAST search.

    Attributes:
        hits (list[BlastHit]): BLAST alignment hits with standard tabular
            columns: qseqid, sseqid, pident, length, mismatch, gapopen,
            qstart, qend, sstart, send, evalue, bitscore.
    """

    hits: list[BlastHit] = Field(
        default_factory=list,
        title="Hits",
        description="BLAST alignment hits",
    )

    @property
    def num_hits(self) -> int:
        """Total number of alignment hits found."""
        return len(self.hits)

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

        if not self.hits:
            warnings.warn(
                "No BLAST results to export. The search returned no hits.",
                UserWarning,
                stacklevel=2,
            )
            return

        path = Path(export_path).with_suffix(f".{file_format}")

        if file_format == "csv":
            # Preserve the established twelve-column CSV contract. Alignment
            # detail remains available on BlastHit and in the JSON export.
            df = pd.DataFrame([hit.model_dump(include=set(_STANDARD_HIT_FIELDS)) for hit in self.hits])
            df.to_csv(path, index=False)
        elif file_format == "json":
            df = pd.DataFrame([hit.model_dump() for hit in self.hits])
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


class BlastConfig(BaseConfig):
    """Search parameters shared by the online and local BLAST tools.

    Attributes:
        program (BLAST_PROGRAMS): BLAST algorithm (blastn, blastp, blastx,
            tblastn, tblastx).
        evalue (float | None): E-value threshold.
        word_size (int | None): Word size for initial matches.
        gapopen (int | None): Cost to open a gap.
        gapextend (int | None): Cost to extend a gap.
        matrix (SCORING_MATRICES | None): Scoring matrix for protein searches.
        reward (int | None): Nucleotide match reward (blastn only).
        penalty (int | None): Nucleotide mismatch penalty (blastn only).
        threshold (int | None): Min word score for lookup table (protein only).
        comp_based_stats (Literal[0, 1, 2, 3] | None): Composition-based stats
            mode (protein only).
        max_target_seqs (int | None): Max database sequences to report.
        perc_identity (float | None): Min percent identity filter.
        lcase_masking (bool | None): Treat lowercase in FASTA as masked.
        ungapped (bool | None): Ungapped alignment only.
        query_gencode (int | None): Genetic code for translating query
            (blastx/tblastx).
        db_gencode (int | None): Genetic code for translating DB
            (tblastn/tblastx).
    """

    program: BLAST_PROGRAMS = ConfigField(
        default="blastn",
        title="BLAST Program",
        description="BLAST algorithm (blastn/blastp/blastx/tblastn/tblastx).",
    )
    evalue: float | None = ConfigField(
        default=None,
        title="E-value Threshold",
        description="Expectation value threshold for reporting hits; BLAST+ default is 10.0 when unset.",
        gt=0,
    )
    word_size: int | None = ConfigField(
        default=None,
        title="Word Size",
        description="Length of the initial exact match; BLAST+ defaults: 28 (megablast), 11 (blastn), 3 (blastp).",
        ge=2,
    )
    gapopen: int | None = ConfigField(
        default=None,
        title="Gap Open Cost",
        description="Cost to open a gap; BLAST+ defaults: 5 (blastn), 11 (protein programs).",
        ge=0,
    )
    gapextend: int | None = ConfigField(
        default=None,
        title="Gap Extend Cost",
        description="Cost to extend a gap; BLAST+ defaults 2 (blastn), 1 (protein). Not for tblastx.",
        ge=0,
    )
    matrix: SCORING_MATRICES | None = ConfigField(
        default=None,
        title="Scoring Matrix",
        description="Substitution matrix for protein alignments; BLAST+ default is BLOSUM62. Not applicable to blastn.",
    )
    reward: int | None = ConfigField(
        default=None,
        title="Nucleotide Match Reward",
        description="Match reward (blastn only); BLAST+ defaults 1 (megablast), 2 (blastn).",
        ge=0,
    )
    penalty: int | None = ConfigField(
        default=None,
        title="Nucleotide Mismatch Penalty",
        description="Mismatch penalty (blastn, ≤0); BLAST+ defaults -2 (megablast), -3 (others).",
        le=0,
    )
    threshold: int | None = ConfigField(
        default=None,
        title="Word Score Threshold",
        description="Minimum word score for the BLAST lookup table (protein only); BLAST+ default is 11 for blastp.",
        ge=1,
    )
    comp_based_stats: Literal[0, 1, 2, 3] | None = ConfigField(
        default=None,
        title="Composition-Based Statistics",
        description="Composition-based scoring (protein): 0=off, 1=stats, 2=adjust (default), 3=unconditional.",
    )
    max_target_seqs: int | None = ConfigField(
        default=None,
        title="Max Target Sequences",
        description="Maximum number of database sequences to report; unset keeps the backend's default.",
        ge=1,
    )
    perc_identity: float | None = ConfigField(
        default=None,
        title="Percent Identity Cutoff",
        description="Minimum percent identity for reported alignments (0-100); most useful with blastn.",
        ge=0,
        le=100,
    )
    lcase_masking: bool | None = ConfigField(
        default=None,
        title="Lowercase Masking",
        description="Treat lowercase letters in the FASTA input as masked.",
    )
    ungapped: bool | None = ConfigField(
        default=None,
        title="Ungapped Alignment",
        description="Perform ungapped alignment only.",
    )
    query_gencode: int | None = ConfigField(
        default=None,
        title="Query Genetic Code",
        description="Genetic code for translating the query (blastx/tblastx only); BLAST+ default 1 (Standard).",
        ge=1,
    )
    db_gencode: int | None = ConfigField(
        default=None,
        title="Database Genetic Code",
        description="Genetic code for translating database sequences (tblastn/tblastx only); BLAST+ default 1.",
        ge=1,
    )
