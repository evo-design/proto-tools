"""BLAST search against NCBI's databases through NCBI's BLAST web service."""

import io
import re
from typing import Any, Literal

from proto_tools.tools.sequence_alignment.blast.shared_data_models import (
    BlastConfig,
    BlastHit,
    BlastSearchInput,
    BlastSearchOutput,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField
from proto_tools.utils.base_config import DEFAULT_TIMEOUT

BLAST_DATABASES = Literal[
    "nt",  # Nucleotide collection
    "nr",  # Non-redundant protein sequences
    "refseq_rna",  # RefSeq RNA sequences
    "refseq_protein",  # RefSeq protein sequences
    "swissprot",  # Swiss-Prot protein sequences
    "pdb",  # Protein Data Bank
    "pataa",  # Patent protein sequences
    "patnt",  # Patent nucleotide sequences
]

# Config field name → NCBI BLAST URL API parameter, for the fields the web service accepts.
_QBLAST_PARAM_MAP = {
    "evalue": "expect",
    "max_target_seqs": "hitlist_size",
    "word_size": "word_size",
    "matrix": "matrix_name",
    "reward": "nucl_reward",
    "penalty": "nucl_penalty",
    "threshold": "threshold",
    "comp_based_stats": "composition_based_statistics",
    "perc_identity": "perc_ident",
    "entrez_query": "entrez_query",
    "megablast": "megablast",
    "ungapped": "ungapped_alignment",
    "lcase_masking": "lcase_mask",
    "query_gencode": "genetic_code",
    "db_gencode": "db_genetic_code",
}


# ============================================================================
# Data Models
# ============================================================================
class BlastSearchConfig(BlastConfig):
    """Configuration for a BLAST search on NCBI's servers.

    Searches go through NCBI's BLAST URL API, which accepts the parameters
    below. Query coverage, masking and low-complexity filters, strand
    selection, task presets, threads and raw BLAST+ flags are only available
    with ``local-blast-search``.

    Attributes:
        program (BLAST_PROGRAMS): BLAST algorithm (blastn, blastp, blastx,
            tblastn, tblastx).
        database (BLAST_DATABASES): NCBI database to search.
        entrez_query (str | None): Restrict the search with an Entrez query.
        megablast (bool | None): Use MegaBLAST (blastn only).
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
        max_target_seqs (int | None): Max database sequences to report; NCBI
            returns 50 when unset.
        perc_identity (float | None): Min percent identity filter.
        lcase_masking (bool | None): Treat lowercase in FASTA as masked.
        ungapped (bool | None): Ungapped alignment only.
        query_gencode (int | None): Genetic code for translating query
            (blastx/tblastx).
        db_gencode (int | None): Genetic code for translating DB
            (tblastn/tblastx).
        timeout (int | None): Max seconds for the whole search. NCBI often
            queues a search for several minutes, so a short limit fails.
        ncbi_email (str | None): Optional contact email. NCBI usage policy
            asks for both ``tool`` and ``email`` for traceability. Defaults
            to the ``NCBI_EMAIL`` environment variable; an explicit value
            passed to the config overrides the env var.
    """

    ncbi_email: str | None = ConfigField(
        title="NCBI Email",
        description="Optional contact email for NCBI.",
        credential="NCBI_EMAIL",
    )
    timeout: int | None = ConfigField(
        title="Timeout",
        default=DEFAULT_TIMEOUT,
        ge=1,
        description="Max seconds for the search. NCBI often queues searches for minutes. None: no limit.",
        include_in_key=False,
    )
    database: BLAST_DATABASES = ConfigField(
        default="nt",
        title="NCBI Database",
        description="NCBI database to search against (e.g. `nt`, `nr`, `swissprot`, `pdb`).",
    )
    entrez_query: str | None = ConfigField(
        default=None,
        title="Entrez Query",
        description="Restrict the search with an Entrez query (e.g. `Homo sapiens[Organism]`).",
    )
    megablast: bool | None = ConfigField(
        default=None,
        title="Use MegaBLAST",
        description="Use the MegaBLAST algorithm for `blastn` (faster, optimized for highly similar sequences).",
    )


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return BlastSearchInput(query="MKTLLILAVVAAALA")


def example_config() -> dict[str, Any]:
    """The example query is a protein, so search it as one."""
    return {"program": "blastp", "database": "swissprot"}


@tool(
    key="blast-search",
    label="BLAST Search",
    category="sequence_alignment",
    input_class=BlastSearchInput,
    config_class=BlastSearchConfig,
    output_class=BlastSearchOutput,
    description="Search sequences against NCBI's BLAST databases through NCBI's BLAST web service",
    example_input=example_input,
    example_config=example_config,
    in_process=True,
    local_only="blast-search calls NCBI's BLAST web service, so there is nothing to deploy",
    cacheable=True,
)
def run_blast_search(
    inputs: BlastSearchInput,
    config: BlastSearchConfig,
    instance: Any = None,
) -> BlastSearchOutput:
    """Search sequences against NCBI's BLAST databases.

    Submits the query to NCBI's BLAST service, polls until the search
    finishes, and parses the returned alignments.

    Args:
        inputs (BlastSearchInput): Validated BLAST search input.
        config (BlastSearchConfig): Validated BLAST search configuration.
        instance (Any): Unused by this HTTP-only tool.

    Returns:
        BlastSearchOutput: Structured output with BLAST alignment hits.

    Raises:
        ValueError: If a FASTA query is empty or has duplicate identifiers, or
            NCBI's response does not match the submitted queries.

    Examples:
        >>> from proto_tools.tools.sequence_alignment import run_blast_search, BlastSearchInput, BlastSearchConfig
        >>> inputs = BlastSearchInput(query="ATGCGTAAA")
        >>> config = BlastSearchConfig(program="blastn", database="nt")
        >>> result = run_blast_search(inputs, config)
        >>> print(f"Found {result.num_hits} hits")
    """
    del instance
    from Bio import SeqIO
    from Bio.Blast import NCBIXML

    from proto_tools.tools.sequence_alignment.blast._online_client import search_xml

    # Preserve every FASTA record and its identifier, including no-hit queries.
    query_ids: list[str] | None = None
    if inputs.query_type == "fasta_path":
        sequences = list(SeqIO.parse(inputs.query, "fasta"))  # type: ignore[no-untyped-call]
        query_ids = [record.id for record in sequences]
        if not sequences or any(not record.seq for record in sequences):
            raise ValueError("Online BLAST requires nonempty FASTA records")
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("Online BLAST requires unique FASTA identifiers")
        query_seq = "".join(f">{record.id}\n{record.seq}\n" for record in sequences)
        query_length = sum(len(record.seq) for record in sequences)
    else:
        query_seq = str(inputs.query)
        query_length = len(query_seq)

    qblast_kwargs: dict[str, Any] = {
        qblast_key: getattr(config, config_field)
        for config_field, qblast_key in _QBLAST_PARAM_MAP.items()
        if getattr(config, config_field) is not None
    }

    # gapcosts requires combining two fields into a single string
    if config.gapopen is not None or config.gapextend is not None:
        go = config.gapopen if config.gapopen is not None else 11
        ge = config.gapextend if config.gapextend is not None else 1
        qblast_kwargs["gapcosts"] = f"{go} {ge}"

    raw_xml = search_xml(
        {
            "PROGRAM": config.program,
            "DATABASE": config.database,
            "QUERY": query_seq,
            **{key.upper(): value for key, value in qblast_kwargs.items()},
        },
        timeout=config.timeout,
        client_identity=config._client_identity,
        email=config.ncbi_email,
    )

    blast_records = list(NCBIXML.parse(io.StringIO(raw_xml)))  # type: ignore[no-untyped-call]
    returned_ids = [record.query.split()[0] for record in blast_records]
    if query_ids is not None:
        if len(returned_ids) != len(query_ids) or set(returned_ids) != set(query_ids):
            raise ValueError("Online BLAST response query identifiers do not match submitted FASTA")
    elif len(blast_records) != 1:
        raise ValueError("Online BLAST single-sequence response must contain one query")
    hits = _blast_results_to_hits(blast_records)

    return BlastSearchOutput(
        metadata={
            "program": config.program,
            "database": config.database,
            "query_length": query_length,
            "query_ids": returned_ids,
        },
        hits=hits,
    )


# ============================================================================
# Helper Functions
# ============================================================================
def _blast_results_to_hits(blast_records: Any) -> list[BlastHit]:
    """Convert Biopython BLAST records to BlastHit objects.

    Produces the standard BLAST fields plus aligned query and subject strings.
    BTOP is unavailable from Biopython's XML representation and remains
    ``None`` for online results.

    Args:
        blast_records (Any): List of Bio.Blast.Record objects from NCBIXML.parse.

    Returns:
        list[BlastHit]: List of BLAST alignment hits.
    """
    hits = []
    for record in blast_records:
        query_id = record.query.split()[0]
        for alignment in record.alignments:
            for hsp in alignment.hsps:
                align_len = getattr(hsp, "align_length", len(hsp.match))
                ident = hsp.identities if isinstance(hsp.identities, int) else 0
                gaps = getattr(hsp, "gaps", 0)
                gaps = gaps if isinstance(gaps, int) else 0
                gap_opens = sum(len(re.findall(r"-+", seq)) for seq in (hsp.query, hsp.sbjct))
                hits.append(
                    BlastHit(
                        qseqid=query_id,
                        sseqid=getattr(alignment, "accession", alignment.hit_id),
                        pident=(ident / align_len * 100) if align_len > 0 else 0,
                        length=align_len,
                        mismatch=align_len - ident - gaps,
                        gapopen=gap_opens,
                        qstart=hsp.query_start,
                        qend=hsp.query_end,
                        sstart=hsp.sbjct_start,
                        send=hsp.sbjct_end,
                        evalue=hsp.expect,
                        bitscore=hsp.bits,
                        qseq=hsp.query,
                        sseq=hsp.sbjct,
                    )
                )

    return hits
