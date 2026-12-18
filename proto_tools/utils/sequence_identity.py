"""proto_tools/utils/sequence_identity.py.

MMseqs2 near-copy rule for novelty checks of designed sequences.

Each design is searched against the task's references with ``mmseqs easy-search``.
For DNA/RNA this is a nucleotide search on both strands; for proteins it is a protein
search. A hit counts when it covers at least 80% of the design (``qcov``) or at least
80% of the reference (``tcov``). A padded copy covers the reference and a trimmed copy
covers the design, so both count. A design fails as a copy when a counted hit's
identity (``fident``: identical columns over alignment columns) is above the cap.
Identity exactly at the cap passes. The cap defaults to 0.80.

A hit that does not count is extended without gaps along its diagonal to the length of
the shorter sequence, clipped to the overlap, and identity is recomputed over that span
(identical letters over span length). The extended hit counts by the same coverage rule.
This catches short designs whose local alignment stops at mismatches. Hits that already
count are kept as MMseqs2 reports them.

With ``circular=True`` each reference is searched joined to itself, so a rotated copy
aligns in one piece. Reference coverage is measured against the original length, capped
at 1. Without it, MMseqs2 splits a rotated copy at the origin and each piece covers less.

U and T are the same letter (RNA is searched as DNA). IUPAC ambiguity codes are
accepted; MMseqs2 scores them as unknown residues, and the extension counts only
identical letters.

The search runs the ``mmseqs`` binary (MMseqs2 18-8cc5c, as pinned by the mmseqs2
toolkit) as a subprocess.
"""

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Alphabet = Literal["dna", "rna", "protein"]

DEFAULT_MAX_IDENTITY = 0.8
MIN_COVERAGE = 0.8

# Sensitivity settings. A nucleotide k-mer of 7 with sensitivity 7.5 finds 20-30 nt copies.
# An E-value ceiling of 1e6 keeps short alignments, and --mask 0 keeps low-complexity
# copies searchable. --alignment-mode 3 with a backtrace (-a 1) gives exact identical-column
# counts (without the backtrace, nucleotide searches report nident 0). --max-seq-len covers
# plasmids of up to 100 kb.
NUCLEOTIDE_ARGS = ("--search-type", "3", "--strand", "2", "-k", "7")
PROTEIN_ARGS = ("--search-type", "1")
COMMON_ARGS = (
    "-s", "7.5", "-e", "1000000", "--mask", "0", "--alignment-mode", "3", "-a", "1", "--max-seq-len", "100000",
)  # fmt: skip
_FORMAT = "query,target,nident,alnlen,qstart,qend,qlen,tstart,tend,tlen"

_NUCLEOTIDE_LETTERS = re.compile(r"[ACGTURYSWKMBDHVN]+")
_PROTEIN_LETTERS = re.compile(r"[A-Z*]+")
_TOLERANCE = 1e-9
_COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")


@dataclass(frozen=True)
class CopyHit:
    """One MMseqs2 hit of a design against a reference.

    Attributes:
        reference_index (int): Index of the reference in the input list.
        identity (float): Identical columns divided by alignment columns (MMseqs2 ``fident``).
        query_coverage (float): Fraction of the design covered by the alignment (``qcov``).
        target_coverage (float): Fraction of the reference covered by the alignment (``tcov``).
    """

    reference_index: int
    identity: float
    query_coverage: float
    target_coverage: float


@dataclass(frozen=True)
class CopyResult:
    """Near-copy verdict for one design.

    Attributes:
        passes (bool): True when no counted hit has identity above the cap.
        nearest (CopyHit | None): Counted hit with the highest identity, or None when no hit counts.
    """

    passes: bool
    nearest: CopyHit | None


def _normalize(sequence: str, alphabet: Alphabet) -> str:
    sequence = sequence.upper()
    if alphabet in ("dna", "rna"):
        pattern, sequence = _NUCLEOTIDE_LETTERS, sequence.replace("U", "T")
    elif alphabet == "protein":
        pattern = _PROTEIN_LETTERS
    else:
        raise ValueError(f"Unknown alphabet {alphabet!r}; expected 'dna', 'rna' or 'protein'")
    if not pattern.fullmatch(sequence):
        raise ValueError(f"Sequence is empty or has letters invalid for {alphabet!r}: {sequence[:40]!r}")
    return sequence


def _write_fasta(path: Path, sequences: list[str]) -> None:
    path.write_text("".join(f">{i}\n{s}\n" for i, s in enumerate(sequences)), encoding="ascii")


def _counts(hit: CopyHit) -> bool:
    return max(hit.query_coverage, hit.target_coverage) >= MIN_COVERAGE - _TOLERANCE


def _extend(query: str, target: str, length: int, row: list[int], circular: bool, index: int) -> CopyHit:
    """Extend an MMseqs2 hit without gaps along its diagonal and recompute identity over the span.

    ``target`` is the searched sequence (doubled when circular) and ``length`` the original reference length.
    """
    _, _, _, _, qstart, qend, qlen, tstart, tend, _ = row
    if qstart > qend:  # minus strand: work on the reverse-complemented design
        query, q0, t0 = query.translate(_COMPLEMENT)[::-1], qlen - qstart, tstart - 1
    elif tstart > tend:
        query, q0, t0 = query.translate(_COMPLEMENT)[::-1], qlen - qend, tend - 1
    else:
        q0, t0 = qstart - 1, tstart - 1
    span = min(qlen, length)
    if circular:  # every design position has a partner; keep a window of `span` around the hit
        offset = (t0 - q0) % length
        lo = min(max(q0 - (span - (abs(qend - qstart) + 1)) // 2, 0), qlen - span)
        pairs = zip(query[lo : lo + span], target[(lo + offset) % length :], strict=False)
    else:  # the diagonal's overlap is never longer than the shorter sequence
        offset = t0 - q0
        lo, hi = max(0, -offset), min(qlen, length - offset)
        span = hi - lo
        pairs = zip(query[lo:hi], target[lo + offset : hi + offset], strict=True)
    identical = sum(a == b for a, b in pairs)
    return CopyHit(
        reference_index=index, identity=identical / span, query_coverage=span / qlen, target_coverage=span / length
    )


def find_near_copies(
    designs: list[str],
    references: list[str],
    alphabet: Alphabet,
    max_identity: float = DEFAULT_MAX_IDENTITY,
    *,
    circular: bool = False,
    binary: str = "mmseqs",
    threads: int = 1,
    tmp_dir: str | None = None,
) -> list[CopyResult]:
    """Search designs against references with MMseqs2 and apply the near-copy rule.

    Args:
        designs (list[str]): Designed sequences.
        references (list[str]): Reference sequences (shown examples and/or a pool).
        alphabet (Alphabet): ``dna``, ``rna`` (U and T are equivalent) or ``protein``.
        max_identity (float): Identity cap as a fraction (a prompt's 80% is 0.8); equality passes.
        circular (bool): Treat references as circular (search each joined to itself).
        binary (str): Path to the ``mmseqs`` executable.
        threads (int): MMseqs2 threads.
        tmp_dir (str | None): Directory for the temporary search files (default: system temp).

    Returns:
        list[CopyResult]: One verdict per design, in input order.

    Raises:
        ValueError: If the cap is not a fraction in [0, 1], a sequence is empty or has invalid
            letters, or MMseqs2 reports a query length that differs from the input.
    """
    if not 0 <= max_identity <= 1:
        raise ValueError(f"max_identity must be a fraction in [0, 1], got {max_identity}")
    queries = [_normalize(s, alphabet) for s in designs]
    originals = [_normalize(s, alphabet) for s in references]
    targets = [s + s for s in originals] if circular else originals
    if not queries or not targets:
        return [CopyResult(passes=True, nearest=None) for _ in queries]
    nucleotide = alphabet != "protein"
    best: list[CopyHit | None] = [None] * len(queries)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        work = Path(tmp)
        _write_fasta(work / "queries.fasta", queries)
        _write_fasta(work / "targets.fasta", targets)
        command = [
            binary,
            "easy-search",
            str(work / "queries.fasta"),
            str(work / "targets.fasta"),
            str(work / "hits.tsv"),
            str(work / "tmp"),
            "--dbtype",
            "2" if nucleotide else "1",
            *(NUCLEOTIDE_ARGS if nucleotide else PROTEIN_ARGS),
            *COMMON_ARGS,
            "--max-seqs",
            str(max(1000, len(targets))),
            "--threads",
            str(threads),
            "--format-output",
            _FORMAT,
        ]
        subprocess.run(  # noqa: S603 -- fixed MMseqs2 argv; sequences go through FASTA files
            command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
        )
        for line in (work / "hits.tsv").read_text(encoding="ascii").splitlines():
            row = list(map(int, line.split("\t")))
            q, t, nident, alnlen, qstart, qend, qlen, tstart, tend, _ = row
            if qlen != len(queries[q]):
                raise ValueError(f"MMseqs2 query length {qlen} differs from design {q} ({len(queries[q])})")
            length = len(originals[t])
            hit = CopyHit(
                reference_index=t,
                identity=nident / alnlen,
                query_coverage=(abs(qend - qstart) + 1) / qlen,
                target_coverage=min(1.0, (abs(tend - tstart) + 1) / length),
            )
            if not _counts(hit):
                hit = _extend(queries[q], targets[t], length, row, circular, t)
            if _counts(hit) and (best[q] is None or hit.identity > best[q].identity):
                best[q] = hit
    return [CopyResult(passes=hit is None or hit.identity <= max_identity + _TOLERANCE, nearest=hit) for hit in best]
