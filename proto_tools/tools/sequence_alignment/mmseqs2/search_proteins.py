"""MMseqs2 protein-vs-database search via ``mmseqs easy-search``.

Also defines shared data models (Mmseqs2Hit, Mmseqs2SequenceSearchResult),
constants, and helper functions used by all MMseqs2 search tools.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

if TYPE_CHECKING:
    import pandas as pd

from proto_tools.databases import DatasetRegistry, MMseqs2DatabaseEntry, get_dataset_dir
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    GPUToolConfig,
    InputField,
    ToolInstance,
)

# ============================================================================
# Constants
# ============================================================================

# 0 = let mmseqs auto-detect all available cores.
DEFAULT_THREADS = 0
DEFAULT_SPLIT = 0
DEFAULT_SEARCH_SENSITIVITY = 5.7
# Genome-search wrapper opinion: bias toward higher sensitivity by default.
DEFAULT_GENOME_SENSITIVITY = 7.5
DEFAULT_CLUSTER_SENSITIVITY = 4.0
DEFAULT_MIN_SEQ_ID = 0.0
DEFAULT_CLUSTER_EVALUE = 0.001
DEFAULT_SEARCH_EVALUE = 0.001
DEFAULT_COVERAGE = 0.0
DEFAULT_CLUSTER_COVERAGE = 0.8
DEFAULT_COV_MODE = 0
DEFAULT_CLUSTER_MODE = 0
DEFAULT_SEARCH_MAX_SEQS = 300
DEFAULT_CLUSTER_MAX_SEQS = 20
DEFAULT_NUCL_STRAND = 2
SEARCH_TYPE_NUCLEOTIDE = 3

# Standard column formats for MMseqs2 output
M8_COLUMNS = ["query", "target", "pident", "evalue"]

# Reusable type aliases used across the mmseqs2 toolkit configs.
CovMode = Literal[0, 1, 2, 3, 4, 5]
ClusterMode = Literal[0, 1, 2, 3]
NuclStrand = Literal[0, 1, 2]


# ============================================================================
# Data Models
# ============================================================================
# Shared:
class Mmseqs2Hit(BaseModel):
    """A single MMseqs2 search hit.

    Represents a single alignment between a query sequence and a target sequence
    in the database.

    Attributes:
        target_id (str): Identifier of the target (database) sequence.
        pident (float): Percentage of identical matches (0-100).
        evalue (float): Expected value (E-value) - statistical significance.
    """

    target_id: str = Field(title="Target ID", description="Target sequence identifier from the database")
    pident: float = Field(title="Percent Identity", description="Percentage identity (0-100)")
    evalue: float = Field(title="E-value", description="E-value (expected number of chance matches)")


class Mmseqs2SequenceSearchResult(BaseModel):
    """Results for a single query sequence from an MMseqs2 search.

    Contains all hits found for one query sequence, along with the query
    sequence itself for reference.

    Attributes:
        query_id (str): Identifier of the query sequence.
        query_sequence (str): The input query sequence.
        hits (list[Mmseqs2Hit]): All hits found for this query, sorted by pident descending.
    """

    query_id: str = Field(title="Query ID", description="Query sequence identifier")
    query_sequence: str = Field(title="Query Sequence", description="The input query sequence")
    hits: list[Mmseqs2Hit] = Field(default_factory=list, title="Hits", description="List of hits for this query")

    @property
    def top_hit(self) -> Mmseqs2Hit | None:
        """Get the best hit by percent identity, or None if no hits."""
        return max(self.hits, key=lambda h: h.pident) if self.hits else None

    @property
    def num_hits(self) -> int:
        """Number of hits found for this query."""
        return len(self.hits)

    @property
    def has_hits(self) -> bool:
        """Whether any hits were found for this query."""
        return len(self.hits) > 0


# Input:
class Mmseqs2SearchProteinsInput(BaseToolInput):
    """Query sequences to search.

    Attributes:
        query_sequences (list[str]): List of protein sequence strings (amino acid
            sequences) to search. Labeled positionally (``seq_0``, ``seq_1``, ...)
            as ``query_id`` in the output; results are returned in input order.
    """

    query_sequences: list[str] = InputField(
        title="Query Sequences",
        description="List of protein sequences to search",
    )

    @field_validator("query_sequences", mode="before")
    @classmethod
    def validate_query_sequences(cls, v: Any) -> Any:
        """Validate query sequences input."""
        if not isinstance(v, list):
            raise ValueError(f"query_sequences must be a list, got {type(v)}")
        if not v:
            raise ValueError("query_sequences list cannot be empty")
        if not all(isinstance(item, str) for item in v):
            raise ValueError("All items in query_sequences list must be strings")
        return v


# Output:
class Mmseqs2SearchProteinsOutput(BaseToolOutput):
    """Output from MMseqs2 protein search.

    Contains per-sequence search results matching the input order.

    Attributes:
        results (list[Mmseqs2SequenceSearchResult]): List of search results, one per
            input sequence. The order matches the input sequences order.
    """

    results: list[Mmseqs2SequenceSearchResult] = Field(
        title="Search Results", description="List of search results, one per input sequence"
    )

    def __len__(self) -> int:
        """Get the number of results."""
        return len(self.results)

    def __getitem__(self, idx: int) -> Mmseqs2SequenceSearchResult:
        """Get a result by index."""
        return self.results[idx]

    def __iter__(self) -> Iterator[Mmseqs2SequenceSearchResult]:  # type: ignore[override]
        """Iterate over the results."""
        return iter(self.results)

    @property
    def total_hits(self) -> int:
        """Total number of hits across all sequences."""
        return sum(r.num_hits for r in self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["m8", "csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "m8"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        import pandas as pd

        path = Path(export_path).with_suffix(f".{file_format}")

        # Flatten results for tabular formats
        data = [
            {
                "query": result.query_id,
                "target": hit.target_id,
                "pident": hit.pident,
                "evalue": hit.evalue,
            }
            for result in self.results
            for hit in result.hits
        ]

        df = (
            pd.DataFrame(data, columns=["query", "target", "pident", "evalue"])
            if data
            else pd.DataFrame(columns=["query", "target", "pident", "evalue"])
        )

        if file_format in ["m8", "csv"]:
            sep = "\t" if file_format == "m8" else ","

            # m8 usually doesn't have header, but csv does.
            # Standard m8 is tab-separated content.
            header = file_format != "m8"
            df.to_csv(path, sep=sep, index=False, header=header)

        elif file_format == "json":
            # Export structured data — use pydantic's model_dump/dict
            json_data = [r.model_dump() for r in self.results]
            with open(path, "w") as f:
                json.dump(json_data, f, indent=2)

        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class Mmseqs2SearchProteinsConfig(GPUToolConfig):
    """Configuration object for MMseqs2 protein search.

    The target collection (inline list or named DB) lives here because every
    query in a run searches against the same target — shared-batch state, not
    per-query data — so the per-item cache key (query + config) correctly
    distinguishes searches whose target collection differs.

    Attributes:
        mmseqs_db (str | None): Target DB (path/slug/AssetRef). Mutually
            exclusive with ``target_sequences``; required at dispatch.
        target_sequences (list[str] | None): Inline target sequences.
            Mutually exclusive with ``mmseqs_db``; required at dispatch.
        threads (int): CPU threads; ``0`` auto-detects all cores (the wrapper
            omits ``--threads`` since ``mmseqs`` rejects ``--threads 0``).
        split (int): Split into N chunks to bound memory; ``0`` = auto.
        split_memory_limit (str | None): Max prefilter memory per split (e.g.
            ``"90G"``); ``None`` uses all system memory.
        sensitivity (float): Prefilter sensitivity (1.0-7.5); higher = slower
            but finds more remote homologs.
        evalue (float): E-value threshold for reported hits.
        min_seq_id (float): Minimum sequence identity (0.0-1.0) for reported hits.
        coverage (float): Minimum aligned-residue fraction (0.0-1.0); semantics
            depend on ``cov_mode``.
        cov_mode (CovMode): 0=query AND target, 1=target, 2=query,
            3-5=length-ratio variants.
        max_seqs (int): Max prefilter results per query.
        only_top_hits (bool): Wrapper filter; keep only the best hit
            (highest pident) per query sequence.
        device (str): A ``gpu`` or ``cuda`` device runs MMseqs2-GPU (``--gpu 1``); requires a ``.idx_pad``
            sibling on the target DB (built via ``mmseqs makepaddedseqdb``).
        extra_args (list[str]): Verbatim ``mmseqs easy-search`` CLI tokens
            for niche flags (e.g. ``["--alignment-mode", "3"]``).
    """

    mmseqs_db: str | None = ConfigField(
        default=None,
        title="MMseqs2 Database",
        description="Target DB (path/slug/AssetRef). Mutually exclusive with `target_sequences`.",
    )
    target_sequences: list[str] | None = ConfigField(
        default=None,
        title="Target Sequences",
        description="Inline target protein sequences. Mutually exclusive with `mmseqs_db`.",
    )
    threads: int = ConfigField(
        title="Number of Threads",
        default=DEFAULT_THREADS,
        ge=0,
        description="CPU threads; `0` lets MMseqs2 auto-detect all available cores.",
        include_in_key=False,
    )
    split: int = ConfigField(
        title="Split",
        default=DEFAULT_SPLIT,
        ge=0,
        description="Split input into N chunks for memory-bounded prefiltering; `0` picks the best split automatically.",
    )
    split_memory_limit: str | None = ConfigField(
        title="Split Memory Limit",
        default=None,
        description="Max prefilter memory per split (e.g. `90G`) for large DB indexes; None uses all system memory.",
    )
    sensitivity: float = ConfigField(
        title="Search Sensitivity",
        default=DEFAULT_SEARCH_SENSITIVITY,
        ge=1.0,
        le=7.5,
        description="Prefilter sensitivity (1.0-7.5); higher = slower but more remote homologs found.",
    )
    evalue: float = ConfigField(
        title="E-value Threshold",
        default=DEFAULT_SEARCH_EVALUE,
        gt=0.0,
        description="E-value threshold for reported hits; raise to keep weaker matches.",
    )
    min_seq_id: float = ConfigField(
        title="Minimum Sequence Identity",
        default=DEFAULT_MIN_SEQ_ID,
        ge=0.0,
        le=1.0,
        description="Minimum sequence identity (0-1) for reported hits; raise to filter to closer homologs.",
    )
    coverage: float = ConfigField(
        title="Coverage Threshold",
        default=DEFAULT_COVERAGE,
        ge=0.0,
        le=1.0,
        description="Minimum aligned-residue fraction (0-1); semantics depend on `cov_mode`.",
    )
    cov_mode: CovMode = ConfigField(
        title="Coverage Mode",
        default=DEFAULT_COV_MODE,
        description=("How `coverage` is measured: 0=query AND target, 1=target, 2=query, 3-5=length-ratio variants."),
    )
    max_seqs: int = ConfigField(
        title="Max Prefilter Hits",
        default=DEFAULT_SEARCH_MAX_SEQS,
        ge=1,
        description="Max prefilter results per query; raise for deeper searches at the cost of runtime/memory.",
    )
    only_top_hits: bool = ConfigField(
        title="Only Top Hits",
        default=True,
        description="Wrapper-side filter: when True, keep only the best hit (highest pident) per query sequence.",
    )
    device: str = ConfigField(
        title="Device",
        default="cpu",
        description="`gpu` (or `gpu:N`) runs MMseqs2-GPU, needing a `*.idx_pad` index beside the DB; `cpu` runs on CPU.",
    )
    extra_args: list[str] = ConfigField(
        title="Extra CLI Arguments",
        default=[],
        description="Verbatim `mmseqs easy-search` tokens for niche flags (e.g. `['--alignment-mode', '3']`).",
    )

    def cpu_warning(self) -> str | None:
        """MMseqs2 defaults to cpu by design, so a cpu run carries no GPU advice."""
        return None

    @property
    def uses_gpu_search(self) -> bool:
        """Whether the resolved ``device`` selects MMseqs2-GPU, which runs on cuda only."""
        from proto_tools.utils.device import parse_device_string

        return parse_device_string(self.device).kind == "cuda"

    @field_validator("target_sequences", mode="before")
    @classmethod
    def _validate_target_sequences(cls, v: Any) -> Any:
        """Validate target sequences when provided inline."""
        if v is None:
            return v
        if not isinstance(v, list):
            raise ValueError(f"target_sequences must be a list, got {type(v)}")
        if not v:
            raise ValueError("target_sequences list cannot be empty")
        if not all(isinstance(item, str) for item in v):
            raise ValueError("All items in target_sequences list must be strings")
        return v

    @model_validator(mode="after")
    def _validate_target_xor(self) -> Mmseqs2SearchProteinsConfig:
        """At most one of `mmseqs_db` / `target_sequences` may be set; dispatch raises if both unset."""
        if self.mmseqs_db is not None and self.target_sequences is not None:
            raise ValueError("mmseqs2-search-proteins: `mmseqs_db` and `target_sequences` are mutually exclusive.")
        return self

    @classmethod
    def minimal(cls, **kwargs: Any) -> Mmseqs2SearchProteinsConfig:
        """Cheap-mode defaults: bundle an inline 2-sequence target so ``Config.minimal()`` works without args."""
        if "mmseqs_db" not in kwargs and "target_sequences" not in kwargs:
            kwargs["target_sequences"] = ["MKTL", "ARND"]
        return super().minimal(**kwargs)  # type: ignore[return-value]


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples (queries only; target lives on Config)."""
    return Mmseqs2SearchProteinsInput(query_sequences=["MKTL"])


@tool(
    key="mmseqs2-search-proteins",
    local_only=(
        "mmseqs2-search-proteins searches a target collection staged on your own disk, which is not "
        "available on a remote worker. Run locally with device='cpu'."
    ),
    label="MMseqs2 Protein Search",
    category="sequence_alignment",
    input_class=Mmseqs2SearchProteinsInput,
    config_class=Mmseqs2SearchProteinsConfig,
    output_class=Mmseqs2SearchProteinsOutput,
    description="Search protein sequences using MMseqs2 with per-sequence results",
    example_input=example_input,
    iterable_input_fields=["query_sequences"],
    iterable_output_field="results",
    max_chunk_size=32,
    cacheable=True,
    uses_gpu=True,
)
def run_mmseqs2_search_proteins(
    inputs: Mmseqs2SearchProteinsInput,
    config: Mmseqs2SearchProteinsConfig,
    instance: Any = None,
) -> Mmseqs2SearchProteinsOutput:
    """Perform protein sequence search using MMseqs2.

    Searches query protein sequences against a target database and returns
    per-sequence results with all hits.

    Args:
        inputs (Mmseqs2SearchProteinsInput): Validated input containing query sequences.
        config (Mmseqs2SearchProteinsConfig): Configuration with search parameters and
            the target collection (``mmseqs_db`` or inline ``target_sequences``).

        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        Mmseqs2SearchProteinsOutput: Per-sequence search results in input order.

    Raises:
        FileNotFoundError: If target database cannot be found.
        RuntimeError: If MMseqs2 command execution fails.

    Examples:
        >>> inputs = Mmseqs2SearchProteinsInput(query_sequences=["MSKGEELFT", "MVLSPADKTN"])
        >>> config = Mmseqs2SearchProteinsConfig(mmseqs_db="/path/to/protein_db")
        >>> result = run_mmseqs2_search_proteins(inputs, config)
        >>> print(f"Found {result[0].num_hits} hits for first sequence")
        >>> if result[0].top_hit:
        ...     print(f"Top hit: {result[0].top_hit.pident}% identity")
    """
    if config.mmseqs_db is None and config.target_sequences is None:
        raise ValueError(
            "mmseqs2-search-proteins: provide exactly one of `mmseqs_db` or `target_sequences` on Mmseqs2SearchProteinsConfig."
        )
    sequences = inputs.query_sequences
    sequence_ids = [f"seq_{i}" for i in range(len(sequences))]
    num_sequences = len(sequences)

    # GPU mode needs a pre-built padded DB; inline targets are CPU-only.
    mmseqs_db_for_dispatch: str | None = None
    if config.target_sequences is not None:
        if config.uses_gpu_search:
            raise ValueError(
                "mmseqs2-search-proteins: a GPU device requires a pre-built GPU-padded "
                "MMseqs2 DB; inline `target_sequences` aren't supported in GPU mode."
            )
    else:
        # mmseqs_db is non-None here (the no-target guard above already returned).
        assert config.mmseqs_db is not None  # mypy narrowing
        mmseqs_db_for_dispatch, resolved_registry_db = _resolve_registered_mmseqs_db(
            config.mmseqs_db,
            use_gpu=config.uses_gpu_search,
        )
        if config.uses_gpu_search and not resolved_registry_db:
            padded_stem = _resolve_gpu_db_stem(mmseqs_db_for_dispatch)
            if padded_stem is None:
                raise ValueError(
                    f"mmseqs2-search-proteins: a GPU device requires a GPU-padded MMseqs2 DB "
                    f"alongside {config.mmseqs_db!r}. Build one with:\n"
                    f"  mmseqs createdb <fasta> <db>     # only if your input is a FASTA file\n"
                    f"  mmseqs makepaddedseqdb <db> <db>.idx_pad\n"
                    f"or set device='cpu'."
                )
            mmseqs_db_for_dispatch = padded_stem

    output_data = ToolInstance.dispatch(
        "mmseqs2",
        {
            "device": config.device,
            "operation": "protein_search",
            "sequences": sequences,
            "sequence_ids": sequence_ids,
            "mmseqs_db": mmseqs_db_for_dispatch,
            "target_sequences": config.target_sequences,
            "threads": config.threads,
            "split": config.split,
            "split_memory_limit": config.split_memory_limit,
            "sensitivity": config.sensitivity,
            "evalue": config.evalue,
            "min_seq_id": config.min_seq_id,
            "coverage": config.coverage,
            "cov_mode": config.cov_mode,
            "max_seqs": config.max_seqs,
            "extra_args": list(config.extra_args),
            "m8_columns": M8_COLUMNS,
        },
        instance=instance,
        config=config,
    )

    # Parse results
    raw_output = output_data["stdout"]
    df = _parse_m8_output(raw_output)

    # Filter to top hits if requested
    if config.only_top_hits and not df.empty:
        df = _filter_top_hits(df)

    # Build per-sequence results
    results = _build_sequence_search_results(sequences, sequence_ids, df)

    return Mmseqs2SearchProteinsOutput(
        metadata={
            "mmseqs_db": config.mmseqs_db,
            "threads": config.threads,
            "sensitivity": config.sensitivity,
            "evalue": config.evalue,
            "min_seq_id": config.min_seq_id,
            "coverage": config.coverage,
            "cov_mode": config.cov_mode,
            "max_seqs": config.max_seqs,
            "only_top_hits": config.only_top_hits,
            "num_sequences": num_sequences,
            "device": config.device,
            "resolved_mmseqs_db": mmseqs_db_for_dispatch,
        },
        results=results,
    )


# ============================================================================
# Helper Functions
# ============================================================================
def _resolve_registered_mmseqs_db(mmseqs_db: str, *, use_gpu: bool) -> tuple[str, bool]:
    """Resolve a registered dataset name to the provisioned MMseqs2 DB stem."""
    if mmseqs_db not in DatasetRegistry.list_all():
        return mmseqs_db, False

    entry = DatasetRegistry.get(mmseqs_db)
    if not isinstance(entry, MMseqs2DatabaseEntry):
        raise ValueError(f"mmseqs2-search-proteins: registered dataset {mmseqs_db!r} is not an MMseqs2 database.")
    if entry.molecule_type != "protein":
        raise ValueError(
            f"mmseqs2-search-proteins: registered dataset {mmseqs_db!r} has "
            f"molecule_type={entry.molecule_type!r}; use a protein dataset."
        )
    if use_gpu and entry.gpu_db is None:
        raise ValueError(f"mmseqs2-search-proteins: registered dataset {mmseqs_db!r} does not support GPU search.")

    stem = entry.search_db(get_dataset_dir(mmseqs_db), gpu=use_gpu)
    if not Path(f"{stem}.dbtype").is_file():
        raise FileNotFoundError(
            f"mmseqs2-search-proteins: registered dataset {mmseqs_db!r} is not provisioned: "
            f"expected {stem}.dbtype.\n"
            "Provision with:\n"
            f"  python -m proto_tools.tools.sequence_alignment.mmseqs2.setup_databases {mmseqs_db}"
        )
    return str(stem), True


def _resolve_gpu_db_stem(mmseqs_db: str) -> str | None:
    """Resolve the GPU-padded MMseqs2 DB stem to pass to ``easy-search --gpu 1``.

    Per the proto-tools convention (matching ``databases/entries/uniref30_2302.py``
    and the existing ``mmseqs2-homology-search`` tool), the GPU-padded DB built
    via ``mmseqs makepaddedseqdb <stem> <stem>.idx_pad`` lives at
    ``<stem>.idx_pad``. A valid padded DB also has the standard MMseqs2
    metadata file ``<padded_stem>.dbtype`` alongside.

    Args:
        mmseqs_db (str): Path to an MMseqs2 DB stem (regular or padded), or a
            directory containing one. FASTA inputs always return ``None`` —
            ``easy-search --gpu 1`` requires a padded DB, not a raw FASTA.

    Returns:
        str | None: The padded DB stem path if a valid padded DB is found,
            otherwise ``None``.
    """
    db = Path(mmseqs_db)

    def _is_valid_padded_db(stem: Path) -> bool:
        return stem.exists() and Path(f"{stem}.dbtype").is_file()

    # Case 1: user passed the padded DB stem directly.
    if db.name.endswith(".idx_pad") and _is_valid_padded_db(db):
        return str(db)

    # Case 2: padded sibling at <db>.idx_pad (proto-tools convention).
    sibling = db.parent / f"{db.name}.idx_pad"
    if _is_valid_padded_db(sibling):
        return str(sibling)

    # Case 3: passed path is a directory containing a padded DB.
    if db.is_dir():
        for cand in sorted(db.glob("*.idx_pad")):
            if _is_valid_padded_db(cand):
                return str(cand)

    return None


def _parse_m8_output(raw_output: str) -> pd.DataFrame:
    """Parse raw m8 tabular output string into a pandas DataFrame.

    Args:
        raw_output (str): Raw tab-separated m8 output text from MMseqs2.

    Returns:
        pd.DataFrame: pandas.DataFrame with columns: query, target, pident, evalue.
    """
    import pandas as pd

    col_names = ["query", "target", "pident", "evalue"]

    if not raw_output.strip():
        return pd.DataFrame(columns=col_names)

    try:
        df = pd.read_csv(io.StringIO(raw_output), sep="\t", header=None, names=col_names)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=col_names)
    except Exception as e:
        raise ValueError(f"mmseqs2-search-proteins: failed to parse m8 output ({len(raw_output)} bytes): {e}") from e

    return df


def _filter_top_hits(df: pd.DataFrame) -> pd.DataFrame:
    """Filter DataFrame to keep only the best hit per query sequence.

    Args:
        df (pd.DataFrame): DataFrame containing search results with 'query' and 'pident' columns.

    Returns:
        pd.DataFrame: DataFrame with one row per unique query sequence (best pident).
    """
    if df.empty:
        return df
    return df.loc[df.groupby("query")["pident"].idxmax()].reset_index(drop=True)


def _build_sequence_search_results(
    sequences: list[str], sequence_ids: list[str], df: pd.DataFrame
) -> list[Mmseqs2SequenceSearchResult]:
    """Build per-sequence search results from DataFrame.

    Args:
        sequences (list[str]): List of input sequences.
        sequence_ids (list[str]): List of sequence identifiers corresponding to sequences.
        df (pd.DataFrame): DataFrame with MMseqs2 search results.

    Returns:
        list[Mmseqs2SequenceSearchResult]: List of Mmseqs2SequenceSearchResult objects, one per input sequence.
    """
    results = []
    for seq, seq_id in zip(sequences, sequence_ids, strict=False):
        # Get hits for this sequence
        if not df.empty and "query" in df.columns:
            seq_df = df[df["query"] == seq_id]
            hits = [
                Mmseqs2Hit(
                    target_id=row["target"],
                    pident=row["pident"],
                    evalue=row["evalue"],
                )
                for _, row in seq_df.iterrows()
            ]
            # Sort by pident descending
            hits.sort(key=lambda h: h.pident, reverse=True)
        else:
            hits = []

        results.append(
            Mmseqs2SequenceSearchResult(
                query_id=seq_id,
                query_sequence=seq,
                hits=hits,
            )
        )

    return results
