"""BLAST search against a database on this machine with the BLAST+ command-line tools."""

import csv
import io
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import model_validator

from proto_tools.tools.sequence_alignment.blast.shared_data_models import (
    _ALIGNMENT_DETAIL_FIELDS,
    _STANDARD_HIT_FIELDS,
    BlastConfig,
    BlastHit,
    BlastSearchInput,
    BlastSearchOutput,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField, ToolInstance

BLAST_TASKS = Literal[
    "megablast",
    "dc-megablast",
    "blastn",
    "blastn-short",
    "blastp",
    "blastp-short",
    "blastp-fast",
    "blastx",
    "blastx-fast",
    "tblastn",
    "tblastn-fast",
]

# Typed config fields that map 1:1 to BLAST+ CLI flags of the same name.
_CLI_PARAMS = (
    "evalue",
    "word_size",
    "gapopen",
    "gapextend",
    "matrix",
    "reward",
    "penalty",
    "threshold",
    "comp_based_stats",
    "max_target_seqs",
    "perc_identity",
    "qcov_hsp_perc",
    "soft_masking",
    "lcase_masking",
    "dust",
    "seg",
    "task",
    "ungapped",
    "strand",
    "query_gencode",
    "db_gencode",
)


# ============================================================================
# Data Models
# ============================================================================
class LocalBlastSearchConfig(BlastConfig):
    """Configuration for a BLAST+ search against a local database.

    Attributes:
        program (BLAST_PROGRAMS): BLAST algorithm (blastn, blastp, blastx,
            tblastn, tblastx).
        database (str | None): Path to a local BLAST database stem, without
            file extensions. Required; build one with ``blast-create-db``.
        num_threads (int): CPU threads for the search.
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
        max_target_seqs (int | None): Max database sequences to report; BLAST+
            keeps 500 when unset.
        perc_identity (float | None): Min percent identity filter.
        qcov_hsp_perc (float | None): Min query coverage per HSP.
        soft_masking (bool | None): Soft masking for initial matches.
        lcase_masking (bool | None): Treat lowercase in FASTA as masked.
        dust (str | None): Low-complexity filter for nucleotide queries.
        seg (str | None): Low-complexity filter for protein queries.
        task (BLAST_TASKS | None): Task preset.
        ungapped (bool | None): Ungapped alignment only.
        strand (Literal['both', 'plus', 'minus'] | None): Query strand
            (blastn/blastx/tblastx).
        query_gencode (int | None): Genetic code for translating query
            (blastx/tblastx).
        db_gencode (int | None): Genetic code for translating DB
            (tblastn/tblastx).
        extra_args (list[str]): Verbatim BLAST+ CLI tokens for niche flags
            not exposed above (e.g. ``["-max_hsps", "1"]``).
    """

    database: str | None = ConfigField(
        default=None,
        title="Local BLAST Database",
        description="Path to a local BLAST database stem (no file extensions). Required.",
    )
    num_threads: int = ConfigField(
        default=4,
        ge=1,
        title="Number of Threads",
        description="CPU threads for the BLAST+ search (upstream BLAST+ default is 1).",
        include_in_key=False,
    )
    qcov_hsp_perc: float | None = ConfigField(
        default=None,
        title="Query Coverage Per HSP",
        description="Minimum query coverage percentage per HSP (0-100).",
        ge=0,
        le=100,
    )
    soft_masking: bool | None = ConfigField(
        default=None,
        title="Soft Masking",
        description="Apply filter as soft masks (seeding only); BLAST+ defaults True (blastn), False (protein).",
    )
    dust: str | None = ConfigField(
        default=None,
        title="DUST Filter",
        description="Nucleotide low-complexity filter: `yes`, `no`, or `level window linker` (default `20 64 1`).",
    )
    seg: str | None = ConfigField(
        default=None,
        title="SEG Filter",
        description="Protein low-complexity filter: `yes`, `no`, or `window locut hicut` (blastp default `no`).",
    )
    task: BLAST_TASKS | None = ConfigField(
        default=None,
        title="BLAST Task",
        description="Task preset (e.g. `megablast`, `blastp-fast`, `blastx-fast`); flips multiple defaults at once.",
    )
    strand: Literal["both", "plus", "minus"] | None = ConfigField(
        default=None,
        title="Query Strand",
        description="Query strand(s) to search; BLAST+ default is `both`. Only for blastn, blastx, tblastx.",
    )
    extra_args: list[str] = ConfigField(
        default=[],
        title="Extra CLI Arguments",
        description="Verbatim BLAST+ CLI tokens for niche flags (e.g. `['-max_hsps', '1']`).",
    )

    @model_validator(mode="after")
    def _database_required(self) -> "LocalBlastSearchConfig":
        """A local search has nothing to search without a database."""
        if not self.database:
            raise ValueError("database is required: the path to a local BLAST database stem")
        return self


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples: a fragment of the GFP fixture."""
    return BlastSearchInput(query="MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEG")


def example_config() -> dict[str, Any]:
    """Search the database ``blast-create-db``'s example builds from the GFP fixture.

    Run ``blast-create-db``'s example first; until then this database does not exist.
    """
    return {"program": "blastp", "database": str(Path(__file__).parent / "example_input_fixture")}


@tool(
    key="local-blast-search",
    label="Local BLAST Search",
    category="sequence_alignment",
    input_class=BlastSearchInput,
    config_class=LocalBlastSearchConfig,
    output_class=BlastSearchOutput,
    description="Search sequences against a local BLAST database with the BLAST+ command-line tools",
    example_input=example_input,
    example_config=example_config,
    local_only=(
        "local-blast-search searches a BLAST database on your own disk, which no remote worker has. "
        "Run locally with device='cpu', or search NCBI's databases with blast-search."
    ),
    cacheable=True,
)
def run_local_blast_search(
    inputs: BlastSearchInput,
    config: LocalBlastSearchConfig,
    instance: Any = None,
) -> BlastSearchOutput:
    """Search sequences against a local BLAST database.

    Runs the selected BLAST+ program in the toolkit's environment and parses
    its tabular output, including aligned sequences and BTOP strings.

    Args:
        inputs (BlastSearchInput): Validated BLAST search input.
        config (LocalBlastSearchConfig): Validated local BLAST configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        BlastSearchOutput: Structured output with BLAST alignment hits.

    Raises:
        RuntimeError: If the BLAST+ search fails.

    Examples:
        >>> from proto_tools.tools.sequence_alignment import (
        ...     run_local_blast_search,
        ...     BlastSearchInput,
        ...     LocalBlastSearchConfig,
        ... )
        >>> inputs = BlastSearchInput(query="ATGCGTAAA")
        >>> config = LocalBlastSearchConfig(program="blastn", database="/data/blastdb/my_db")
        >>> result = run_local_blast_search(inputs, config)
        >>> print(f"Found {result.num_hits} hits")
    """
    # If query is a raw sequence, write it to a temp FASTA file
    if inputs.query_type == "sequence":
        tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115 -- delete=False requires manual cleanup
            mode="w", suffix=".fasta", delete=False
        )
        tmp.write(f">query\n{inputs.query}\n")
        tmp.close()
        query_path = tmp.name
    else:
        query_path = str(inputs.query)

    cli_args: list[str] = []
    for name in _CLI_PARAMS:
        val = getattr(config, name)
        if val is None:
            continue
        flag = f"-{name}"
        if isinstance(val, bool):
            if val:
                cli_args.append(flag)
        else:
            cli_args.extend([flag, str(val)])
    cli_args.extend(str(arg) for arg in config.extra_args)

    # Alignment strings and BTOP let downstream consumers locate mismatches,
    # including biologically important mismatches near an oligo's 3-prime end.
    if "-outfmt" not in cli_args:
        cli_args.extend(["-outfmt", "6 std qseq sseq btop"])

    input_data = {
        "operation": "local_blast",
        "program": config.program,
        "query_path": query_path,
        "db": config.database,
        "num_threads": config.num_threads,
        "cli_args": cli_args,
        "device": "cpu",
    }
    try:
        output_data = ToolInstance.dispatch(
            "blast",
            input_data,
            instance=instance,
            config=config,
        )
    finally:
        # Clean up temp file if we created one
        if inputs.query_type == "sequence":
            Path(query_path).unlink(missing_ok=True)

    raw_output = output_data["stdout"]
    hits: list[BlastHit] = []
    if raw_output.strip():
        reader = csv.DictReader(
            io.StringIO(raw_output),
            delimiter="\t",
            fieldnames=[*_STANDARD_HIT_FIELDS, *_ALIGNMENT_DETAIL_FIELDS],
        )
        hits.extend(BlastHit(**row) for row in reader)  # type: ignore[arg-type]

    return BlastSearchOutput(
        metadata={
            "program": config.program,
            "database": config.database,
            "num_threads": config.num_threads,
        },
        hits=hits,
    )
