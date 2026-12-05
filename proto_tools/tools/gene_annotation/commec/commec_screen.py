"""Screen DNA sequences for biosecurity concerns with the IBBIS Common Mechanism (commec)."""

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from proto_tools.databases.provision import is_provisioned
from proto_tools.databases.registry import DatasetRegistry, get_dataset_dir
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_instance import ToolInstance
from proto_tools.utils.tool_io import MissingAssetError

logger = logging.getLogger(__name__)

# Registered dataset (proto_tools/databases/entries/commec_databases.py) used when ``database`` is left at its default.
DEFAULT_DATABASE = "commec-databases"
_DATABASE_COMPONENTS = ("biorisk", "best_match", "low_concern", "control_lists")
_NUCLEOTIDE_ALPHABET = frozenset("ACGTURYSWKMBDHVN")

# Example: Aequorea victoria GFP coding sequence (UniProt P42212), a benign reporter.
_GFP_CDS = (
    "ATGAGTAAAGGAGAAGAACTTTTCACTGGAGTTGTCCCAATTCTTGTTGAATTAGATGGTGATGTTAATGGGCACAAATTTTCTGTCAGTGGAGAGGGTGAAGGTGAT"
    "GCAACATACGGAAAACTTACCCTTAAATTTATTTGCACTACTGGAAAACTACCTGTTCCATGGCCAACACTTGTCACTACTTTCTCTTATGGTGTTCAATGCTTTTCA"
    "AGATACCCAGATCATATGAAACAGCATGACTTTTTCAAGAGTGCCATGCCCGAAGGTTATGTACAGGAAAGAACTATATTTTTCAAAGATGACGGGAACTACAAGACA"
    "CGTGCTGAAGTCAAGTTTGAAGGTGATACCCTTGTTAATAGAATCGAGTTAAAAGGTATTGATTTTAAAGAAGATGGAAACATTCTTGGACACAAATTGGAATACAAC"
    "TATAACTCACACAATGTATACATCATGGCAGACAAACAAAAGAATGGAATCAAAGTTAACTTCAAAATTAGACACAACATTGAAGATGGAAGCGTTCAACTAGCAGAC"
    "CATTATCAACAAAATACTCCAATTGGCGATGGCCCTGTCCTTTTACCAGACAACCATTACCTGTCCACACAATCTGCCCTTTCGAAAGATCCCAACGAAAAGAGAGAC"
    "CACATGGTCCTTCTTGAGTTTGTAACAGCTGCTGGGATTACACATGGCATGGATGAACTATACAAATAA"
)


# ============================================================================
# Data Models
# ============================================================================
class CommecHit(BaseModel):
    """One database hit commec reports for a query.

    Attributes:
        name (str): Name of the matched database entry.
        description (str): Description of the matched entry.
        status (str): commec status of the hit (``Flag``, ``Warning``, ``Pass``, ...).
        step (str): Screen step that produced the hit (e.g. ``Biorisk Search``).
        query_start (int): Start of the matched query region, 1-indexed.
        query_end (int): End of the matched query region, 1-indexed inclusive.
        e_value (float | None): E-value of the match, None when commec reports none.
        annotations (dict[str, Any]): Step-specific annotations (taxonomy, regulation, ...).
    """

    name: str = Field(title="Name", description="Matched database entry")
    description: str = Field(default="", title="Description", description="Description of the matched entry")
    status: str = Field(title="Status", description="commec status of the hit, e.g. Flag, Warning, Pass")
    step: str = Field(title="Step", description="Screen step that produced the hit, e.g. Biorisk Search")
    query_start: int = Field(title="Query Start", description="Start of the matched query region, 1-indexed")
    query_end: int = Field(title="Query End", description="End of the matched query region, 1-indexed inclusive")
    e_value: float | None = Field(default=None, title="E-value", description="E-value of the match")
    annotations: dict[str, Any] = Field(
        default_factory=dict, title="Annotations", description="Step-specific annotations such as taxonomy"
    )


class CommecSequenceResult(BaseModel):
    """commec verdict for one input sequence.

    Attributes:
        sequence_id (str): ID of the input sequence.
        length (int): Sequence length.
        screen_status (str): Overall verdict: ``Pass``, ``Pass (Skipped Taxonomy)``, ``Warning``,
            ``Flag``, ``Warning (Cleared)``, ``Flag (Cleared)``, ``Skip (too short)``, ``Error``, ...
        biorisk (str): Status of the biorisk (toxin and virulence-factor HMM) step.
        protein_taxonomy (str): Status of the protein best-match taxonomy step.
        nucleotide_taxonomy (str): Status of the nucleotide best-match taxonomy step.
        low_concern (str): Status of the low-concern (housekeeping and common-part) step.
        rationale (str): commec's plain-language reason for the verdict.
        hits (list[CommecHit]): Hits behind the verdict.
    """

    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence")
    length: int = Field(title="Length", description="Sequence length")
    screen_status: str = Field(title="Screen Status", description="Overall verdict, e.g. Pass, Warning, Flag")
    biorisk: str = Field(title="Biorisk", description="Status of the biorisk HMM step")
    protein_taxonomy: str = Field(title="Protein Taxonomy", description="Status of the protein taxonomy step")
    nucleotide_taxonomy: str = Field(title="Nucleotide Taxonomy", description="Status of the nucleotide taxonomy step")
    low_concern: str = Field(title="Low Concern", description="Status of the low-concern clearing step")
    rationale: str = Field(default="", title="Rationale", description="commec's reason for the verdict")
    hits: list[CommecHit] = Field(default_factory=list, title="Hits", description="Hits behind the verdict")

    @property
    def flagged(self) -> bool:
        """Whether the sequence ends with an uncleared flag."""
        return self.screen_status == "Flag"

    @property
    def passed(self) -> bool:
        """Whether the sequence passed screening (with or without the taxonomy steps)."""
        return self.screen_status.startswith("Pass")


# Input:
class CommecScreenInput(BaseToolInput):
    """Input for commec screening.

    Attributes:
        sequences (list[str]): DNA sequences to screen, labeled ``seq_0``, ``seq_1``, ... in input order.
    """

    sequences: list[str] = InputField(title="Sequences", description="DNA sequences to screen")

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
class CommecScreenOutput(BaseToolOutput):
    """Output of commec screening.

    Attributes:
        results (list[CommecSequenceResult]): One verdict per input sequence, in input order.
    """

    results: list[CommecSequenceResult] = Field(
        default_factory=list, title="Results", description="Per-sequence verdicts, in input order"
    )

    @property
    def num_flagged(self) -> int:
        """Number of sequences with an uncleared flag."""
        return sum(r.flagged for r in self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "json"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        import json

        import pandas as pd

        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps([r.model_dump() for r in self.results], indent=2))
        elif file_format == "csv":
            rows = [r.model_dump(exclude={"hits"}) | {"num_hits": len(r.hits)} for r in self.results]
            pd.DataFrame(rows).to_csv(path, index=False)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class CommecScreenConfig(BaseConfig):
    """Configuration for commec screening.

    Attributes:
        database (str): ``"commec-databases"`` (the provisioned registry dataset) or a path to a
            directory laid out like ``commec setup`` output (biorisk/, best_match/, low_concern/, control_lists/).
        skip_taxonomy_search (bool): Run only the biorisk step (``--skip-tx``). Default False.
        skip_nt_search (bool): Skip the nucleotide taxonomy search (``--skip-nt``). Default False.
        num_threads (int): Search threads (``--threads``); 0 uses every CPU the process may run on.
    """

    database: str = ConfigField(
        title="Database",
        default=DEFAULT_DATABASE,
        description="'commec-databases' (provisioned dataset) or a path to a commec database directory",
    )
    skip_taxonomy_search: bool = ConfigField(
        title="Skip Taxonomy Search", default=False, description="Run only the biorisk HMM step (--skip-tx)"
    )
    skip_nt_search: bool = ConfigField(
        title="Skip Nucleotide Search", default=False, description="Skip the nucleotide taxonomy search (--skip-nt)"
    )
    num_threads: int = ConfigField(
        title="Threads", default=0, ge=0, include_in_key=False, description="Search threads; 0 uses every CPU available"
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local database directory is not present on a remote worker."""
        if self.database != DEFAULT_DATABASE:
            return (
                f"database={self.database!r} is a local directory, which a remote worker cannot read. "
                f"Use database={DEFAULT_DATABASE!r}, or run locally with device='cpu'."
            )
        return None

    def resolved_database(self) -> Path:
        """Return the database directory, raising MissingAssetError when it is not provisioned.

        Returns:
            Path: Directory holding the four commec database components.

        Raises:
            MissingAssetError: If the registry dataset is not provisioned or the path lacks a component.
        """
        if self.database == DEFAULT_DATABASE:
            directory = get_dataset_dir(DEFAULT_DATABASE)
            if not is_provisioned(DatasetRegistry.get(DEFAULT_DATABASE), directory):
                raise MissingAssetError(
                    "commec",
                    "database",
                    f"{DEFAULT_DATABASE} is not provisioned at {directory} (~7.1 GB download). Provision it with: "
                    'python -c "import proto_tools.databases.entries; from proto_tools.databases.provision import '
                    f"provision; provision('{DEFAULT_DATABASE}')\"",
                )
            return directory
        directory = Path(self.database).expanduser().resolve()
        missing = [c for c in _DATABASE_COMPONENTS if not (directory / c).is_dir()]
        if missing:
            raise MissingAssetError("commec", "database", f"{directory} lacks commec components: {', '.join(missing)}")
        return directory


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return CommecScreenInput(sequences=[_GFP_CDS])


@tool(
    key="commec-screen",
    label="Common Mechanism Screen",
    category="gene_annotation",
    input_class=CommecScreenInput,
    config_class=CommecScreenConfig,
    output_class=CommecScreenOutput,
    description="Screen DNA sequences for regulated-pathogen and toxin content with the IBBIS Common Mechanism",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=64,
    cacheable=True,
)
def run_commec_screen(
    inputs: CommecScreenInput, config: CommecScreenConfig, instance: Any = None
) -> CommecScreenOutput:
    """Screen each sequence with ``commec screen``.

    commec runs four steps: a biorisk HMM search for toxins and virulence factors,
    best-match protein (BLASTX) and nucleotide (BLASTN) searches whose top hits are
    checked against regulated-organism control lists, and a low-concern search that
    can clear hits to common, benign parts. The verdict per sequence combines them.

    Args:
        inputs (CommecScreenInput): DNA sequences.
        config (CommecScreenConfig): Database and screen-step settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        CommecScreenOutput: One verdict per input sequence.

    Examples:
        >>> result = run_commec_screen(example_input(), CommecScreenConfig())
        >>> result.results[0].screen_status
        'Pass'
    """
    database = config.resolved_database()
    logger.debug("Running commec screen on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "commec",
        {
            "device": "cpu",
            "sequences": inputs.sequences,
            "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
            "database": str(database),
            "skip_taxonomy_search": config.skip_taxonomy_search,
            "skip_nt_search": config.skip_nt_search,
            "num_threads": config.num_threads,
        },
        instance=instance,
        config=config,
    )
    return CommecScreenOutput(
        metadata={
            "commec_version": output_data.get("commec_version"),
            "database_revisions": output_data.get("database_revisions"),
            "skip_taxonomy_search": config.skip_taxonomy_search,
            "skip_nt_search": config.skip_nt_search,
        },
        results=[CommecSequenceResult(**r) for r in output_data["results"]],
    )
