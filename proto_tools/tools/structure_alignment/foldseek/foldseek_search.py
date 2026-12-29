"""Wraps Foldseek structural search — both the public server and the local CLI.

Remote mode (default): submit a query PDB to https://search.foldseek.com, poll
for completion, download the result archive, return parsed alignment hits
across one or more reference databases (PDB100, AlphaFold DB).

Local mode: dispatch ``foldseek easy-search`` against a user-provided Foldseek
database via the standalone env binary.
"""

import io
import json
import logging
import platform
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from proto_tools.entities import Structure
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    InputField,
    ToolInstance,
    build_http_session,
    poll_until_complete,
    request_with_retry,
)
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

_FOLDSEEK_BASE = "https://search.foldseek.com"
_REQUEST_TIMEOUT_SECONDS = 30
_RESULT_DOWNLOAD_TIMEOUT_SECONDS = 120
_HTTP_RETRIES = 2
_BACKOFF_SECONDS = 1.0
_USER_AGENT = "proto-tools/foldseek-search-v1"
_LOCAL_DB_PSEUDONAME = "local_db"  # placeholder for FoldseekHit.database in local mode
_M8_STANDARD_COLUMNS = 12  # BLAST M8 columns every Foldseek mode emits; metric columns follow

_HitT = TypeVar("_HitT", bound="FoldseekHit")

FoldseekDatabase = Literal[
    "pdb100",
    "afdb50",
    "afdb-swissprot",
    "afdb-proteome",
    "mgnify_esm30",
    "gmgcl_id",
    "BFVD",
    "cath50",
    "bfmd",
]
FoldseekMode = Literal["3diaa", "tmalign", "lolalign"]
FoldseekSearchMode = Literal["remote", "local"]


def _require_linux_x86_64_for_gpu(use_gpu: bool) -> None:
    """Raise unless use_gpu can run here — the Foldseek GPU build is Linux x86_64 only."""
    if use_gpu and not (platform.system() == "Linux" and platform.machine() == "x86_64"):
        raise ValueError(
            "use_gpu=True requires a Linux x86_64 host with an NVIDIA GPU "
            f"(current: {platform.system()} {platform.machine()}); set use_gpu=False to run on CPU."
        )


# ============================================================================
# Data Models
# ============================================================================


class FoldseekHitMetrics(Metrics):
    """TM-scores Foldseek reports for one alignment.

    The public server returns a standard 12-column M8 file with no TM-scores, so these
    are present for local search only.

    Metrics documented in ``metric_spec``:
        alignment_tm_score (float): TM-score normalized by the number of aligned
            residue pairs, renormalized from what Foldseek reports (see
            :func:`_rescale_alignment_tm_score`). Foldseek's default
            ``--tmscore-threshold-mode`` compares against this one. Range 0-1.
        query_tm_score (float): TM-score normalized by query length. Range 0-1.
        target_tm_score (float): TM-score normalized by target length. Range 0-1.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "alignment_tm_score": {
            "availability": "local search only",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "query_tm_score": {
            "availability": "local search only",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "target_tm_score": {
            "availability": "local search only",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
    }


# TODO(steineggerlab/foldseek#640): drop once binary_config.py pins a release carrying the fix.
def _rescale_alignment_tm_score(value: float, row: list[str]) -> float:
    """Return ``value`` normalized by the aligned pair count rather than one less than it.

    Foldseek normalizes ``alntmscore`` by ``min(qend - qstart, tend - tstart)``, a difference of
    inclusive endpoints and so one short of the pairs it summed over. Every value is therefore
    scaled by ``D / (D - 1)``, and a perfect self-match reports ``L / (L - 1)`` rather than 1.0
    (steineggerlab/foldseek#416). ``qtmscore`` and ``ttmscore`` pass true lengths and are correct.

    Foldseek prints the score to four significant digits, so renormalizing a rounded value can
    leave a perfect match a fraction above 1.0; the result is capped, since no TM-score exceeds 1.

    Args:
        value (float): ``alntmscore`` as Foldseek reported it.
        row (list[str]): The M8 row it came from, for the alignment's coordinates.

    Returns:
        float: The score renormalized, or ``value`` where the span is degenerate.
    """
    span = min(int(row[7]) - int(row[6]), int(row[9]) - int(row[8]))
    return min(value * span / (span + 1), 1.0) if span > 0 else value


class FoldseekHit(BaseModel):
    """One Foldseek alignment hit (one row from a result M8 file).

    Attributes:
        database (str): Source database the hit came from (e.g. 'pdb100').
        target_id (str): Database-specific target identifier (e.g. '1tup_A',
            'AF-P04637-F1').
        sequence_identity (float): Sequence identity over the aligned region,
            as a fraction in [0, 1].
        alignment_length (int): Length of the aligned region in residues.
        mismatches (int): Number of mismatched columns.
        gap_openings (int): Number of gap-opening events.
        query_start (int): 1-indexed start position in the query.
        query_end (int): 1-indexed end position in the query.
        target_start (int): 1-indexed start position in the target.
        target_end (int): 1-indexed end position in the target.
        evalue (float): Expectation value.
        bit_score (float): Bit score.
        metrics (FoldseekHitMetrics | None): TM-scores for this alignment, or
            ``None`` when the M8 file carries no TM-score columns.
        metric_columns (ClassVar[tuple[str, ...]]): Metric names in the order the
            extended M8 appends them after the 12 standard columns.
        metrics_class (ClassVar[type[FoldseekHitMetrics]]): Container ``from_m8_row``
            fills with ``metric_columns``.
    """

    model_config = ConfigDict(extra="forbid")

    metric_columns: ClassVar[tuple[str, ...]] = ("alignment_tm_score", "query_tm_score", "target_tm_score")
    metrics_class: ClassVar[type[FoldseekHitMetrics]] = FoldseekHitMetrics

    database: str = Field(title="Database", description="Source database the hit came from")
    target_id: str = Field(title="Target ID", description="Database-specific target identifier")
    sequence_identity: float = Field(
        title="Sequence Identity",
        description="Sequence identity over aligned region (0-1)",
        ge=0.0,
        le=1.0,
    )
    alignment_length: int = Field(title="Alignment Length", description="Aligned region length in residues", ge=0)
    mismatches: int = Field(title="Mismatches", description="Mismatched columns", ge=0)
    gap_openings: int = Field(title="Gap Openings", description="Gap-opening events", ge=0)
    query_start: int = Field(title="Query Start", description="Query start (1-indexed)", ge=1)
    query_end: int = Field(title="Query End", description="Query end (1-indexed)", ge=1)
    target_start: int = Field(title="Target Start", description="Target start (1-indexed)", ge=1)
    target_end: int = Field(title="Target End", description="Target end (1-indexed)", ge=1)
    evalue: float = Field(
        title="E-value",
        description="Foldseek e-value; smaller values are more significant",
        ge=0.0,
    )
    bit_score: float = Field(title="Bit Score", description="Foldseek alignment bit score; higher is better")
    metrics: FoldseekHitMetrics | None = Field(
        default=None,
        title="TM-scores",
        description="TM-scores for this alignment (local search only)",
    )

    @model_validator(mode="after")
    def _validate_ranges(self) -> "FoldseekHit":
        """1-indexed alignment ranges must satisfy start <= end."""
        if self.query_start > self.query_end:
            raise ValueError(f"query_start ({self.query_start}) must be <= query_end ({self.query_end})")
        if self.target_start > self.target_end:
            raise ValueError(f"target_start ({self.target_start}) must be <= target_end ({self.target_end})")
        return self

    @classmethod
    def from_m8_row(cls: type[_HitT], row: list[str], database: str) -> _HitT:
        """Build a hit from one tab-split M8 row.

        Sequence identity in column 3 is encoded as a percentage (0-100) and is
        normalized to a fraction in [0, 1]. The metric columns past the twelfth are
        optional and taken in ``metric_columns`` order for as far as the row reaches,
        so a row with none of them leaves ``metrics`` unset.

        Args:
            row (list[str]): One M8 line split on tabs; at least 12 columns.
            database (str): Database the row's target came from.

        Returns:
            _HitT: The parsed hit, of whichever subclass this is called on.

        Raises:
            ValueError: If a numeric column does not parse.
            ValidationError: If a parsed value violates the model's bounds.
        """
        values = {
            name: float(row[_M8_STANDARD_COLUMNS + i])
            for i, name in enumerate(cls.metric_columns)
            if len(row) > _M8_STANDARD_COLUMNS + i
        }
        if "alignment_tm_score" in values:
            values["alignment_tm_score"] = _rescale_alignment_tm_score(values["alignment_tm_score"], row)
        metrics = cls.metrics_class.model_validate(values) if values else None
        return cls(
            database=database,
            target_id=row[1],
            sequence_identity=float(row[2]) / 100.0,
            alignment_length=int(row[3]),
            mismatches=int(row[4]),
            gap_openings=int(row[5]),
            query_start=int(row[6]),
            query_end=int(row[7]),
            target_start=int(row[8]),
            target_end=int(row[9]),
            evalue=float(row[10]),
            bit_score=float(row[11]),
            metrics=metrics,
        )


class FoldseekSearchInput(BaseToolInput):
    """Input for Foldseek structural search.

    Attributes:
        structure (Structure): Query structure. Accepts a ``Structure`` object,
            a file path, or raw PDB/CIF content; normalised internally.
    """

    structure: Structure = InputField(
        title="Query Structure",
        description="Query structure (Structure object, file path, or raw PDB/CIF string)",
    )


class FoldseekSearchConfig(BaseConfig):
    """Configuration for Foldseek search (remote or local).

    Attributes:
        search_mode (FoldseekSearchMode): 'remote' (default) hits the public
            Foldseek server; 'local' runs the Foldseek CLI against a local DB.
        databases (list[FoldseekDatabase]): Remote-only — server-hosted
            databases to search.
        mode (FoldseekMode): Remote-only — alignment mode; '3diaa' (default)
            is fast 3Di+AA local; 'tmalign' is global; 'lolalign' is local LoL.
        poll_interval_seconds (float): Remote-only — delay between status polls.
        timeout_seconds (float): Remote-only — max wall-clock time for the search.
        local_db (str | None): Local-only (required) — path to a local Foldseek DB.
        evalue (float): Local-only — E-value cutoff (lower = stricter).
        sensitivity (float): Local-only — prefilter sensitivity (1.0-9.5;
            higher = slower + more sensitive).
        max_seqs (int): Local-only — max prefilter targets per query.
        alignment_type (Literal[0, 1, 2, 3]): Local-only — alignment scoring
            method (0=3Di, 1=TMalign, 2=3Di+AA, 3=LoL).
        tmscore_threshold (float): Local-only — keep alignments with TM-score
            above this (0-1). 0.0 keeps all.
        lddt_threshold (float): Local-only — keep alignments with LDDT above
            this (0-1). 0.0 keeps all.
        num_threads (int): Local-only — CPU threads.
        use_gpu (bool): Local-only — run with --gpu 1 on a Linux x86_64 NVIDIA GPU host.
    """

    search_mode: FoldseekSearchMode = ConfigField(
        title="Search Mode",
        default="remote",
        description="'remote' (search.foldseek.com) or 'local' (local Foldseek CLI)",
    )
    databases: list[FoldseekDatabase] = ConfigField(
        title="Databases",
        default_factory=lambda: ["pdb100", "afdb50"],
        description="Remote-only — server-hosted reference databases to search",
    )
    mode: FoldseekMode = ConfigField(
        title="Alignment Mode",
        default="3diaa",
        description="Remote-only — '3diaa' (fast 3Di+AA local), 'tmalign' (global), or 'lolalign' (local, slow)",
    )
    poll_interval_seconds: float = ConfigField(
        title="Poll Interval (seconds)",
        default=5.0,
        ge=1.0,
        description="Remote-only — delay between status polls",
        include_in_key=False,
    )
    timeout_seconds: float = ConfigField(
        title="Timeout (seconds)",
        default=600.0,
        ge=10.0,
        description="Remote-only — max wall-clock time for the search",
        include_in_key=False,
    )
    local_db: str | None = ConfigField(
        title="Local Foldseek Database",
        default=None,
        description="Path to a local Foldseek DB or a directory of PDB files (required for local mode)",
    )
    evalue: float = ConfigField(
        title="E-value Threshold",
        default=10.0,
        ge=0.0,
        description="E-value cutoff. Lower = stricter (1e-3 for confident homologs; default 10.0 reports all)",
    )
    sensitivity: float = ConfigField(
        title="Sensitivity",
        default=9.5,
        ge=1.0,
        le=9.5,
        description="Prefilter sensitivity (1.0-9.5). Lower = faster, higher = more sensitive (default 9.5)",
    )
    max_seqs: int = ConfigField(
        title="Max Sequences",
        default=1000,
        ge=1,
        description="Max prefilter targets per query. Raise to surface more hits at cost of runtime",
    )
    alignment_type: Literal[0, 1, 2, 3] = ConfigField(
        title="Alignment Type",
        default=2,
        description="Alignment scoring: 0=3Di SW, 1=TMalign, 2=3Di+AA (default), 3=LoL",
    )
    tmscore_threshold: float = ConfigField(
        title="TM-score Threshold",
        default=0.0,
        ge=0.0,
        le=1.0,
        description="TM-score floor for hits (0-1). 0.0 keeps all; 0.5 ≈ same fold",
    )
    lddt_threshold: float = ConfigField(
        title="LDDT Threshold",
        default=0.0,
        ge=0.0,
        le=1.0,
        description="LDDT floor for hits (0-1). 0.0 keeps all; 0.7+ = high local accuracy",
    )
    num_threads: int = ConfigField(
        title="Threads (local)", default=4, ge=1, description="CPU threads for local search", include_in_key=False
    )
    use_gpu: bool = ConfigField(
        title="Use GPU",
        default=False,
        description="Local-only — run `--gpu 1` on a Linux x86_64 NVIDIA GPU host (driver >= 525.60.13).",
    )

    _REMOTE_ONLY_DEFAULTS = {  # noqa: RUF012
        "databases": ["pdb100", "afdb50"],
        "mode": "3diaa",
        "poll_interval_seconds": 5.0,
        "timeout_seconds": 600.0,
    }
    _LOCAL_ONLY_DEFAULTS = {  # noqa: RUF012
        "local_db": None,
        "evalue": 10.0,
        "sensitivity": 9.5,
        "max_seqs": 1000,
        "alignment_type": 2,
        "tmscore_threshold": 0.0,
        "lddt_threshold": 0.0,
        "num_threads": 4,
        "use_gpu": False,
    }

    @model_validator(mode="after")
    def validate_mode_requirements(self) -> "FoldseekSearchConfig":
        """Reject missing required local fields and warn about settings for the other mode."""
        if self.search_mode == "local" and not self.local_db:
            raise ValueError("local_db is required when search_mode='local'")

        ignored_table = self._LOCAL_ONLY_DEFAULTS if self.search_mode == "remote" else self._REMOTE_ONLY_DEFAULTS
        kind = "local-only" if self.search_mode == "remote" else "remote-only"
        for name, default in ignored_table.items():
            if getattr(self, name) != default:
                logger.warning("Config field '%s' is %s and is ignored in %s mode.", name, kind, self.search_mode)
        if self.search_mode == "local":
            _require_linux_x86_64_for_gpu(self.use_gpu)
        return self

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:
        """Local-DB search can't run on a remote worker — the database lives on the caller's machine."""
        if self.search_mode == "local":
            return (
                "search_mode='local' needs a local Foldseek database, which can't be staged to "
                f"device='{device}'. Use search_mode='remote', or run locally with device='cpu'."
            )
        return None

    def local_execution_reason(self, device: RemoteDevice) -> str | None:
        """Remote search is an HTTP call to the public Foldseek server, so a worker adds only a hop."""
        if self.search_mode == "remote":
            return (
                f"search_mode='remote' queries the public Foldseek server over HTTP, so "
                f"device='{device}' would only add a network hop."
            )
        return None

    @property
    def gpus_per_instance(self) -> int:
        """Number of GPUs the configured search uses (1 for local GPU search, else 0)."""
        return 1 if self.use_gpu and self.search_mode == "local" else 0


class FoldseekSearchOutput(BaseToolOutput):
    """Output from Foldseek structural search.

    Attributes:
        ticket_id (str): Remote job ticket ID (re-fetchable for ~24h);
            empty in local mode.
        hits (list[FoldseekHit]): All alignment hits across the queried
            databases, in the order Foldseek returned them.
        num_hits (int): ``len(hits)``.
        databases_queried (list[str]): Databases included in this search;
            in local mode contains the single local DB path.
        result_url (str): Remote result-archive URL; empty in local mode.
    """

    ticket_id: str = Field(
        title="Ticket ID",
        description="Foldseek job ticket ID (remote only; empty in local mode)",
    )
    hits: list[FoldseekHit] = Field(default_factory=list, title="Hits", description="All alignment hits")
    num_hits: int = Field(title="Number of Hits", description="Total number of hits", ge=0)
    databases_queried: list[str] = Field(title="Databases Queried", description="Databases included in the search")
    result_url: str = Field(title="Result URL", description="Foldseek result archive URL (remote only)")

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "json"

    def _export_output(self, export_path: Any, file_format: str) -> None:
        if file_format == "json":
            path = Path(export_path).with_suffix(".json")
            with path.open("w", encoding="utf-8") as f:
                json.dump(self.model_dump(mode="json"), f, indent=2)
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================


# Shared 65-residue fixture; foldseek rejects too-short structures.
_EXAMPLE_PDB_PATH = str(Path(__file__).parents[1] / "example_input_fixture.pdb")


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return FoldseekSearchInput(structure=Structure.from_file(_EXAMPLE_PDB_PATH))


@tool(
    key="foldseek-search",
    label="Foldseek Search",
    category="structure_alignment",
    input_class=FoldseekSearchInput,
    config_class=FoldseekSearchConfig,
    output_class=FoldseekSearchOutput,
    description="Search Foldseek structural homology against PDB100/AlphaFold DB (remote) or a local DB (local)",
    uses_gpu=False,
    example_input=example_input,
    cacheable=True,
)
def run_foldseek_search(
    inputs: FoldseekSearchInput,
    config: FoldseekSearchConfig,
    instance: Any = None,
) -> FoldseekSearchOutput:
    """Run a Foldseek structural search.

    Dispatches to the public server (remote) or the local Foldseek CLI based
    on ``config.search_mode``.

    Args:
        inputs (FoldseekSearchInput): Query structure.
        config (FoldseekSearchConfig): Search-mode + per-mode options.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        FoldseekSearchOutput: Alignment hits, plus ticket_id / result_url
            when running in remote mode.
    """
    if config.search_mode == "local":
        return _local_search(inputs, config, instance=instance)
    return _remote_search(inputs, config)


def _remote_search(inputs: FoldseekSearchInput, config: FoldseekSearchConfig) -> FoldseekSearchOutput:
    """Remote mode — submit, poll, download archive, parse M8 per database."""
    session = build_http_session(
        http_retries=_HTTP_RETRIES,
        backoff_seconds=_BACKOFF_SECONDS,
        user_agent=_USER_AGENT,
        allowed_methods=["GET", "POST"],
    )
    try:
        logger.update_status("Submitting search")  # type: ignore[attr-defined]
        ticket_id = _submit(inputs.structure.structure_pdb, list(config.databases), config.mode, session)
        logger.update_status("Waiting for search results")  # type: ignore[attr-defined]
        poll_until_complete(
            session,
            f"{_FOLDSEEK_BASE}/api/ticket/{ticket_id}",
            poll_interval_seconds=config.poll_interval_seconds,
            timeout_seconds=config.timeout_seconds,
        )
        result_url = f"{_FOLDSEEK_BASE}/api/result/download/{ticket_id}"
        logger.update_status("Downloading search results")  # type: ignore[attr-defined]
        archive_response = request_with_retry(
            lambda: session.get(result_url, timeout=_RESULT_DOWNLOAD_TIMEOUT_SECONDS),
            retries=_HTTP_RETRIES,
            backoff_seconds=_BACKOFF_SECONDS,
        )
        archive_response.raise_for_status()
        hits = _parse_m8_archive(archive_response.content, FoldseekHit, row_to_m8=_remote_row_to_m8)
        return FoldseekSearchOutput(
            ticket_id=ticket_id,
            hits=hits,
            num_hits=len(hits),
            databases_queried=list(config.databases),
            result_url=result_url,
        )
    finally:
        session.close()


def _local_search(
    inputs: FoldseekSearchInput,
    config: FoldseekSearchConfig,
    instance: Any = None,
) -> FoldseekSearchOutput:
    """Local mode — dispatch `foldseek easy-search` via the standalone env."""
    if config.local_db is None:
        raise RuntimeError("Internal: local_db is None in local-mode call")
    output_data = ToolInstance.dispatch(
        "foldseek",
        {
            "operation": "easy_search",
            "structure_text": inputs.structure.structure_pdb,
            "local_db": config.local_db,
            "evalue": config.evalue,
            "sensitivity": config.sensitivity,
            "max_seqs": config.max_seqs,
            "alignment_type": config.alignment_type,
            "tmscore_threshold": config.tmscore_threshold,
            "lddt_threshold": config.lddt_threshold,
            "num_threads": config.num_threads,
            "use_gpu": config.use_gpu,
            "device": "cuda" if config.use_gpu else "cpu",
        },
        instance=instance,
        config=config,
    )
    hits = _parse_m8_text(output_data.get("stdout", ""), database=_LOCAL_DB_PSEUDONAME, hit_class=FoldseekHit)
    return FoldseekSearchOutput(
        ticket_id="",
        hits=hits,
        num_hits=len(hits),
        databases_queried=[config.local_db],
        result_url="",
    )


# ============================================================================
# Private Helpers
# ============================================================================


def _submit(
    structure_text: str,
    databases: list[str],
    mode: str,
    session: requests.Session,
) -> str:
    """Submit a structure to Foldseek and return the job ticket ID."""
    files = {"q": ("query.pdb", structure_text, "chemical/x-pdb")}
    data = [("database[]", db) for db in databases] + [("mode", mode)]
    response = request_with_retry(
        lambda: session.post(
            f"{_FOLDSEEK_BASE}/api/ticket",
            files=files,
            data=data,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        ),
        retries=_HTTP_RETRIES,
        backoff_seconds=_BACKOFF_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    ticket_id = payload.get("id")
    if not isinstance(ticket_id, str) or not ticket_id:
        raise ValueError(f"Foldseek submit returned no ticket ID: {payload}")
    return ticket_id


# search.foldseek.com (MMseqs2-App backend/worker.go) writes its own layout rather than M8, for
# both easy-search and easy-complexsearch:
#   query,theader,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,prob,evalue,bits,qlen,tlen,
#   qaln,taln,tca,tseq[,complexassignid,complexqtmscore,complexttmscore,complexu,complext][,taxid,taxname]
# It has prob before evalue, and theader is the target ID followed by its description.
_REMOTE_PROB_COLUMN = 10


def _remote_row_to_m8(row: list[str]) -> list[str]:
    """Rearrange one search.foldseek.com result row into the 12 standard M8 columns.

    Drops ``prob``, keeps only the target ID from ``theader``, and leaves out the columns past
    ``bits``, so remote hits carry no metrics.

    Args:
        row (list[str]): One tab-split row in the server layout above.

    Returns:
        list[str]: The row in M8 column order.
    """
    target_id = row[1].split(maxsplit=1)[0] if row[1].strip() else row[1]
    return [
        row[0],
        target_id,
        *row[2:_REMOTE_PROB_COLUMN],
        *row[_REMOTE_PROB_COLUMN + 1 : _REMOTE_PROB_COLUMN + 3],
    ]


def _parse_m8_text(
    text: str,
    database: str,
    hit_class: type[_HitT],
    row_to_m8: Callable[[list[str]], list[str]] | None = None,
) -> list[_HitT]:
    """Parse standard or locally extended BLAST M8 text into hits of ``hit_class``.

    Rows with fewer than 12 columns, non-numeric fields, or out-of-range
    coordinates are skipped (logged at warning level).

    Args:
        text (str): M8 text, one tab-separated hit per line.
        database (str): Database the hits came from.
        hit_class (type[_HitT]): Hit model to build each row into.
        row_to_m8 (Callable[[list[str]], list[str]] | None): Rearranges a row whose
            columns are in another layout into M8 order first; ``None`` takes rows as M8.

    Returns:
        list[_HitT]: One hit per well-formed row.
    """
    hits: list[_HitT] = []
    for line in text.splitlines():
        row = line.split("\t")
        if row_to_m8 is not None and len(row) >= _M8_STANDARD_COLUMNS:
            row = row_to_m8(row)
        if len(row) < _M8_STANDARD_COLUMNS:
            continue
        try:
            hits.append(hit_class.from_m8_row(row, database))
        except (ValueError, ValidationError) as exc:
            logger.warning("Skipping malformed Foldseek M8 row %r: %s", line, exc)
            continue
    return hits


def _parse_m8_archive(
    archive_bytes: bytes,
    hit_class: type[_HitT],
    row_to_m8: Callable[[list[str]], list[str]] | None = None,
) -> list[_HitT]:
    """Extract per-database M8 files from a Foldseek result tarball and parse them.

    The archive contains one file per queried database, named ``alis_{db}.m8``.
    Raises ValueError if the bytes aren't a valid gzipped tar (e.g. the server
    returned an HTML error page). ``row_to_m8`` is passed to :func:`_parse_m8_text`.
    """
    hits: list[_HitT] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
            for member in tar.getmembers():
                if not member.isfile() or not member.name.endswith(".m8"):
                    continue
                database = Path(member.name).stem.removeprefix("alis_")
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                text = extracted.read().decode("utf-8", errors="replace")
                hits.extend(_parse_m8_text(text, database, hit_class, row_to_m8))
    except (tarfile.TarError, EOFError) as e:
        raise ValueError(f"Foldseek result is not a valid tar.gz archive (server error?): {e}") from e
    return hits
