"""Tests for BLAST tools."""

import io
import json
import warnings
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from proto_tools.tools.sequence_alignment import (
    BlastHit,
    BlastSearchConfig,
    BlastSearchInput,
    BlastSearchOutput,
    CreateBlastDbConfig,
    CreateBlastDbInput,
    LocalBlastSearchConfig,
    run_blast_search,
    run_create_blast_db,
    run_local_blast_search,
)
from proto_tools.tools.sequence_alignment.blast.blast_search import _blast_results_to_hits
from tests.conftest import (
    benchmark_twice,
    make_persistent_fixture,
    random_dna_sequences,
)
from tests.tool_infra_tests.test_export_functionality import validate_output

_persistent_tool = make_persistent_fixture("blast", gpu=False)


# ── Test data ──────────────────────────────────────────────────────────────

_NUCL_DB_FASTA = """\
>seq1 test_nucleotide_1
ATGCGTAAACCCGGGTTTTTTAAACCCGGGTTTATGCGTAAACCCGGGTTTTTTAAACCCGGGTTTATGCGTAAACCCGGGT
>seq2 test_nucleotide_2
CCCCGGGGAAAATTTTCCCCGGGGAAAATTTTCCCCGGGGAAAATTTTCCCCGGGGAAAATTTTCCCCGGGGAAAATTTTCCC
"""

_PROT_DB_FASTA = """\
>prot1 hemoglobin_alpha
MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALS
>prot2 lysozyme
MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNA
"""


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture
def nucl_blast_db(tmp_path):
    """Create a temporary nucleotide BLAST database."""
    fasta = tmp_path / "nucl.fasta"
    fasta.write_text(_NUCL_DB_FASTA)
    result = run_create_blast_db(
        CreateBlastDbInput(fasta=str(fasta)),
        CreateBlastDbConfig(dbtype="nucl"),
    )
    return result.db_path


@pytest.fixture
def prot_blast_db(tmp_path):
    """Create a temporary protein BLAST database."""
    fasta = tmp_path / "prot.fasta"
    fasta.write_text(_PROT_DB_FASTA)
    result = run_create_blast_db(
        CreateBlastDbInput(fasta=str(fasta)),
        CreateBlastDbConfig(dbtype="prot"),
    )
    return result.db_path


# ── Mock classes for XML parsing tests ─────────────────────────────────────


class _MockHSP:
    """Minimal mock of Bio.Blast.Record.HSP."""

    def __init__(
        self,
        query="ATGC--GTAA",
        sbjct="ATGCAAGTAA",
        match="||||  ||||",
        identities=8,
        gaps=2,
        align_length=10,
        query_start=1,
        query_end=10,
        sbjct_start=1,
        sbjct_end=10,
        expect=1e-5,
        bits=42.0,
    ):
        self.query, self.sbjct, self.match = query, sbjct, match
        self.identities, self.gaps = identities, gaps
        self.align_length = align_length
        self.query_start, self.query_end = query_start, query_end
        self.sbjct_start, self.sbjct_end = sbjct_start, sbjct_end
        self.expect, self.bits = expect, bits


class _MockAlignment:
    """Minimal mock of Bio.Blast.Record.Alignment."""

    def __init__(self, hit_id="gi|123|ref|NM_001.1|", accession="NM_001.1", hsps=None):
        self.hit_id, self.accession = hit_id, accession
        self.hsps = hsps or []


class _MockRecord:
    """Minimal mock of Bio.Blast.Record.Blast."""

    def __init__(self, query="query_1 test query", alignments=None):
        self.query = query
        self.alignments = alignments or []


# ── Input validation ───────────────────────────────────────────────────────


def test_input_raw_sequence():
    assert BlastSearchInput(query="ATGCGTAAA").query_type == "sequence"


def test_input_long_sequence_not_treated_as_path():
    # A sequence longer than the filesystem's NAME_MAX (255) once made the
    # path probe raise OSError(ENAMETOOLONG) instead of classifying it as a
    # sequence; common for DNA queries (introns, CREs).
    query = "ACGT" * 100  # 400 nt
    assert BlastSearchInput(query=query).query_type == "sequence"


def test_input_fasta_path(tmp_path):
    fasta = tmp_path / "test.fasta"
    fasta.write_text(">test\nATGCGTAAA\n")
    inp = BlastSearchInput(query=str(fasta))
    assert inp.query_type == "fasta_path"


def test_input_rejects_invalid_chars():
    with pytest.raises(ValidationError, match="neither a valid sequence nor a path"):
        BlastSearchInput(query="ATGCGT123!@#")


def test_input_rejects_empty():
    with pytest.raises(ValidationError, match="cannot be empty"):
        BlastSearchInput(query="")


def test_input_rejects_nonexistent_path():
    with pytest.raises(ValidationError, match="no such file exists"):
        BlastSearchInput(query="/nonexistent/file.fasta")


# ── Config validation ─────────────────────────────────────────────────────


def test_local_config_requires_a_database():
    with pytest.raises(ValidationError, match="database is required"):
        LocalBlastSearchConfig()


def test_online_config_refuses_a_local_only_field():
    """A BLAST+ flag on blast-search is an error, where the old combined tool warned and dropped it."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        BlastSearchConfig(dust="no")


def test_blast_search_answers_a_remote_device_in_the_main_process(monkeypatch):
    """blast-search declares in_process, so device='modal' runs the NCBI client here instead of dispatching."""
    xml = (Path(__file__).parents[1] / "dummy_data" / "blast_single_hit.xml").read_text()
    monkeypatch.setattr("proto_tools.tools.sequence_alignment.blast._online_client.search_xml", lambda *a, **k: xml)

    def refuse(*args, **kwargs):
        raise AssertionError("blast-search must not reach a remote worker")

    monkeypatch.setattr("proto_tools.modal.dispatch_to_modal", refuse)
    result = run_blast_search(
        BlastSearchInput(query="MKTLLILAVVAAALA"), BlastSearchConfig(program="blastp", device="modal")
    )

    assert result.success, result.errors
    assert result.num_hits >= 1


def test_local_search_builds_blast_plus_arguments_and_removes_its_query_file(monkeypatch):
    """Typed fields become BLAST+ flags (booleans only when true), extra_args follow, and the temp FASTA is deleted."""
    from proto_tools.utils import ToolInstance

    seen: dict = {}

    def fake_dispatch(toolkit, input_data, **kwargs):
        seen.update(input_data, query_existed=Path(input_data["query_path"]).exists())
        return {"stdout": ""}

    monkeypatch.setattr(ToolInstance, "dispatch", staticmethod(fake_dispatch))
    config = LocalBlastSearchConfig(
        database="/data/db", evalue=1e-5, ungapped=True, lcase_masking=False, extra_args=["-max_hsps", "1"]
    )
    run_local_blast_search(BlastSearchInput(query="ACGTACGT"), config)

    assert seen["db"] == "/data/db"
    assert seen["cli_args"] == ["-evalue", "1e-05", "-ungapped", "-max_hsps", "1", "-outfmt", "6 std qseq sseq btop"]
    assert seen["query_existed"]
    assert not Path(seen["query_path"]).exists()


# ── XML → DataFrame parsing ───────────────────────────────────────────────


def test_results_to_hits_field_values():
    hsp = _MockHSP(
        query="ATGC--GTAA",
        sbjct="ATGCAAGTAA",
        identities=8,
        gaps=2,
        align_length=10,
        sbjct_start=101,
        sbjct_end=110,
    )
    aln = _MockAlignment(accession="NM_001.1", hsps=[hsp])
    rec = _MockRecord(query="query_seq description", alignments=[aln])

    hits = _blast_results_to_hits([rec])
    assert len(hits) == 1
    hit = hits[0]

    assert hit.qseqid == "query_seq"
    assert hit.sseqid == "NM_001.1"
    assert hit.pident == pytest.approx(80.0)  # 8/10 * 100
    assert hit.length == 10
    assert hit.mismatch == 0  # 10 - 8 - 2
    assert hit.gapopen == 1  # one gap run in query
    assert hit.qstart == 1
    assert hit.qend == 10
    assert hit.sstart == 101
    assert hit.send == 110
    assert hit.evalue == pytest.approx(1e-5)
    assert hit.bitscore == pytest.approx(42.0)
    assert hit.qseq == "ATGC--GTAA"
    assert hit.sseq == "ATGCAAGTAA"
    assert hit.btop is None


def test_results_to_hits_multiple_gap_opens():
    # query: 1 gap run of 2; subject: 1 gap run of 1 → total = 2
    hsp = _MockHSP(
        query="ATG--CGTAA",
        sbjct="ATGAAC-TAA",
        identities=7,
        gaps=3,
        align_length=10,
    )
    aln = _MockAlignment(hsps=[hsp])
    hits = _blast_results_to_hits([_MockRecord(alignments=[aln])])

    assert len(hits) == 1
    hit = hits[0]
    assert hit.gapopen == 2
    assert hit.mismatch == 0  # 10 - 7 - 3


def test_results_to_hits_no_gaps():
    hsp = _MockHSP(
        query="ATGCGTAACC",
        sbjct="ATGCTTAACC",
        identities=9,
        gaps=0,
        align_length=10,
    )
    aln = _MockAlignment(hsps=[hsp])
    hits = _blast_results_to_hits([_MockRecord(alignments=[aln])])

    assert len(hits) == 1
    hit = hits[0]
    assert hit.gapopen == 0
    assert hit.mismatch == 1  # 10 - 9 - 0
    assert hit.pident == pytest.approx(90.0)


def test_results_to_hits_none_tuple_handling():
    """Biopython sets gaps/identities to (None, None) when XML omits them."""
    hsp = _MockHSP(
        query="ATGCGTAA",
        sbjct="ATGCGTAA",
        identities=8,
        gaps=0,
        align_length=8,
    )
    hsp.gaps = (None, None)
    hsp.identities = (None, None)

    aln = _MockAlignment(hsps=[hsp])
    hits = _blast_results_to_hits([_MockRecord(alignments=[aln])])

    assert len(hits) == 1
    hit = hits[0]
    assert hit.pident == pytest.approx(0.0)  # identities → 0
    assert hit.mismatch == 8  # 8 - 0 - 0


def test_results_to_hits_accession_fallback():
    hsp = _MockHSP()
    aln = _MockAlignment(hit_id="gi|456|ref|XM_002.1|", hsps=[hsp])
    del aln.accession

    hits = _blast_results_to_hits([_MockRecord(alignments=[aln])])
    assert len(hits) == 1
    assert hits[0].sseqid == "gi|456|ref|XM_002.1|"


def test_results_to_hits_multiple_records():
    hsp1 = _MockHSP(identities=8, gaps=0, align_length=8)
    hsp2 = _MockHSP(identities=4, gaps=0, align_length=4)
    rec1 = _MockRecord(
        query="qA desc",
        alignments=[_MockAlignment(accession="A", hsps=[hsp1, hsp2])],
    )
    rec2 = _MockRecord(
        query="qB desc",
        alignments=[_MockAlignment(accession="B", hsps=[hsp1])],
    )

    hits = _blast_results_to_hits([rec1, rec2])
    assert len(hits) == 3  # 2 HSPs from rec1 + 1 from rec2
    assert [h.qseqid for h in hits] == ["qA", "qA", "qB"]


# ── Output ─────────────────────────────────────────────────────────────────


def test_output_export_empty_warns(tmp_path):
    output = BlastSearchOutput()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        output._export_output(tmp_path / "results", "csv")
        assert len(w) == 1
        assert "No BLAST results" in str(w[0].message)


def test_output_export_invalid_format(tmp_path):
    output = BlastSearchOutput(
        hits=[
            BlastHit(
                qseqid="q",
                sseqid="s",
                pident=100.0,
                length=10,
                mismatch=0,
                gapopen=0,
                qstart=1,
                qend=10,
                sstart=1,
                send=10,
                evalue=1e-5,
                bitscore=42.0,
            )
        ]
    )
    with pytest.raises(ValueError, match="Unsupported format"):
        output._export_output(tmp_path / "results", "xlsx")


def test_csv_export_preserves_standard_twelve_column_contract(tmp_path):
    """Additive alignment details do not change the established CSV schema."""
    output = BlastSearchOutput(
        hits=[
            BlastHit(
                qseqid="q",
                sseqid="s",
                pident=75.0,
                length=4,
                mismatch=1,
                gapopen=0,
                qstart=1,
                qend=4,
                sstart=1,
                send=4,
                evalue=0.01,
                bitscore=8.0,
                qseq="ACGT",
                sseq="ACCT",
                btop="2GC1",
            )
        ]
    )

    output._export_output(tmp_path / "results", "csv")

    assert list(pd.read_csv(tmp_path / "results.csv").columns) == [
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
    ]


def test_json_export_retains_alignment_details(tmp_path):
    """The full-fidelity JSON export includes additive aligned strings and BTOP."""
    hit = BlastHit(
        qseqid="q",
        sseqid="s",
        pident=75.0,
        length=4,
        mismatch=1,
        gapopen=0,
        qstart=1,
        qend=4,
        sstart=1,
        send=4,
        evalue=0.01,
        bitscore=8.0,
        qseq="ACGT",
        sseq="ACCT",
        btop="2GC1",
    )
    BlastSearchOutput(hits=[hit])._export_output(tmp_path / "results", "json")

    exported = json.loads((tmp_path / "results.json").read_text())
    assert exported[0]["qseq"] == "ACGT"
    assert exported[0]["sseq"] == "ACCT"
    assert exported[0]["btop"] == "2GC1"


def test_golden_online_xml_parses_alignment_detail():
    """A representative NCBI XML response retains standard and aligned fields."""
    from Bio.Blast import NCBIXML

    fixture = Path(__file__).parent.parent / "dummy_data" / "blast_single_hit.xml"
    records = list(NCBIXML.parse(io.StringIO(fixture.read_text())))

    hit = _blast_results_to_hits(records)[0]
    assert hit.model_dump() == {
        "qseqid": "query",
        "sseqid": "S1",
        "pident": 75.0,
        "length": 4,
        "mismatch": 1,
        "gapopen": 0,
        "qstart": 1,
        "qend": 4,
        "sstart": 1,
        "send": 4,
        "evalue": 0.01,
        "bitscore": 8.0,
        "qseq": "ACGT",
        "sseq": "ACCT",
        "btop": None,
    }


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_env
def test_local_blastn_exact_match(nucl_blast_db):
    """Exact subsequence from the database → 100% identity hit."""
    query = "ATGCGTAAACCCGGGTTTTTTAAACCCGGGTTTATGCGTAAACCCGGGTTTTTTAAACCC"
    result = run_local_blast_search(
        BlastSearchInput(query=query),
        LocalBlastSearchConfig(
            program="blastn",
            database=nucl_blast_db,
            task="blastn",
        ),
    )
    assert result.num_hits >= 1
    assert result.hits[0].pident == pytest.approx(100.0)
    assert result.execution_time > 0
    assert result.metadata["program"] == "blastn"


@pytest.mark.uses_env
def test_local_blastn_no_hits(nucl_blast_db):
    """Unrelated sequence with strict evalue → 0 hits."""
    result = run_local_blast_search(
        BlastSearchInput(query="TATATATATATATATATATATATATATATAT"),
        LocalBlastSearchConfig(
            program="blastn",
            database=nucl_blast_db,
            evalue=1e-10,
            task="blastn",
        ),
    )
    assert result.num_hits == 0


@pytest.mark.uses_env
def test_local_blastn_fasta_file_query(nucl_blast_db, tmp_path):
    """Query from a FASTA file instead of raw sequence."""
    fasta = tmp_path / "query.fasta"
    fasta.write_text(">query\nATGCGTAAACCCGGGTTTTTTAAACCCGGGTTT\n")
    result = run_local_blast_search(
        BlastSearchInput(query=str(fasta)),
        LocalBlastSearchConfig(
            program="blastn",
            database=nucl_blast_db,
            task="blastn",
        ),
    )
    assert result.num_hits >= 1


@pytest.mark.uses_env
def test_local_blastn_reports_alignment_traceback(nucl_blast_db):
    """Local hits carry the aligned query/subject and BTOP traceback."""
    query = "ATGCGTAAACCCGGGTTTTTTAAACCCGGGTTTATGCGTAAACCCGGGTTTTTTAAACCC"
    result = run_local_blast_search(
        BlastSearchInput(query=query),
        LocalBlastSearchConfig(program="blastn", database=nucl_blast_db, task="blastn"),
    )
    hit = result.hits[0]
    assert hit.qseq is not None
    assert hit.sseq is not None
    assert hit.btop is not None


@pytest.mark.uses_env
def test_local_blastp_exact_match(prot_blast_db):
    """Exact protein subsequence → 100% identity hit."""
    query = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH"
    result = run_local_blast_search(
        BlastSearchInput(query=query),
        LocalBlastSearchConfig(
            program="blastp",
            database=prot_blast_db,
        ),
    )
    assert result.num_hits >= 1
    assert result.hits[0].pident == pytest.approx(100.0)


@pytest.mark.uses_env
def test_local_blastp_no_hits(prot_blast_db):
    """Unrelated protein sequence with strict evalue → 0 hits."""
    result = run_local_blast_search(
        BlastSearchInput(query="WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"),
        LocalBlastSearchConfig(
            program="blastp",
            database=prot_blast_db,
            evalue=1e-10,
        ),
    )
    assert result.num_hits == 0


_ONLINE_BLAST_TIMEOUT = 900


@pytest.mark.network
@pytest.mark.uses_env
@pytest.mark.slow
@pytest.mark.skip_ci
def test_online_blastp():
    """Search a known hemoglobin fragment against swissprot → expect hits.

    NCBI's public queue sometimes holds a search for over an hour, which says nothing about this
    client, so the test waits at most ``_ONLINE_BLAST_TIMEOUT`` and skips when the queue is slower.
    """
    try:
        result = run_blast_search(
            BlastSearchInput(query="MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTT"),
            BlastSearchConfig(
                program="blastp",
                database="swissprot",
                max_target_seqs=5,
                timeout=_ONLINE_BLAST_TIMEOUT,
            ),
        )
    except TimeoutError as exc:
        pytest.skip(f"NCBI BLAST queue did not finish within {_ONLINE_BLAST_TIMEOUT}s: {exc}")
    assert isinstance(result, BlastSearchOutput)
    assert result.success, f"BLAST search failed: {result.errors}"
    assert result.num_hits >= 1
    assert len(result.hits) > 0
    assert result.metadata["program"] == "blastp"
    # Hemoglobin is highly conserved, so top hit should be high identity
    assert result.hits[0].pident > 80.0


@pytest.mark.uses_env
def test_full_pipeline_create_db_search_export(tmp_path):
    """Full pipeline: create database → search → export results."""
    # Create database
    fasta = tmp_path / "db.fasta"
    fasta.write_text(_NUCL_DB_FASTA)
    db_result = run_create_blast_db(
        CreateBlastDbInput(fasta=str(fasta)),
        CreateBlastDbConfig(dbtype="nucl", title="Test DB"),
    )
    assert db_result.success is True
    assert Path(db_result.db_path).parent.resolve() == fasta.parent.resolve()

    # Search
    query = "ATGCGTAAACCCGGGTTTTTTAAACCCGGGTTTATGCGTAAACCCGGGTTTTTTAAACCC"
    search_result = run_local_blast_search(
        BlastSearchInput(query=query),
        LocalBlastSearchConfig(
            program="blastn",
            database=db_result.db_path,
            task="blastn",
        ),
    )
    assert search_result.num_hits >= 1

    # Export to CSV and verify round-trip
    search_result._export_output(tmp_path / "results", "csv")
    csv_path = tmp_path / "results.csv"
    assert csv_path.exists()

    loaded = pd.read_csv(csv_path)
    assert len(loaded) == search_result.num_hits
    # Verify CSV has expected BLAST columns
    expected_cols = [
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
    ]
    assert list(loaded.columns) == expected_cols


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


@pytest.mark.benchmark("local-blast-search")
@pytest.mark.slow
def test_local_blast_search_benchmark(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """Benchmark local-blast-search: 20 sequential local blastn searches of a 2000 nt query against a 100-sequence nucleotide DB containing it (cold + warm)."""
    db_seqs = random_dna_sequences(n=100, length=2000, seed=1)
    query = db_seqs[0]
    fasta = tmp_path / "bench_db.fasta"
    fasta.write_text("".join(f">seq_{i}\n{seq}\n" for i, seq in enumerate(db_seqs)))
    db_path = run_create_blast_db(
        CreateBlastDbInput(fasta=str(fasta)),
        CreateBlastDbConfig(dbtype="nucl"),
    ).db_path
    inputs = BlastSearchInput(query=query)
    # device is pinned deliberately: this measures local BLAST+ throughput against a database built
    # on this machine, which local-blast-search (local_only) refuses on a remote device. blast-search
    # would measure NCBI's queue instead — a different thing entirely.
    config = LocalBlastSearchConfig(
        program="blastn",
        database=db_path,
        task="blastn",
        num_threads=4,
        device="cpu",
    )

    def run_batch():
        last = None
        for _ in range(20):
            last = run_local_blast_search(inputs, config)
        return last

    result = benchmark_twice(request, "blast", run_batch)
    validate_output(result)

    assert result.tool_id == "local-blast-search"
    assert isinstance(result, BlastSearchOutput)
    assert result.num_hits >= 1
