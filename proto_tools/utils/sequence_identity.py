"""proto_tools/utils/sequence_identity.py.

MMseqs2 near-copy rule for novelty checks of designed sequences.

Each design is searched against the task's references with ``mmseqs easy-search``.
For DNA/RNA this is a nucleotide search on both strands; for proteins it is a protein
search. A hit counts when it covers at least 80% of the design (``qcov``) or at least
80% of the reference (``tcov``). A padded copy covers the reference and a trimmed copy
covers the design, so both count. A design fails as a copy when a counted hit's
identity (``fident``: identical columns over alignment columns) is above the cap.
Identity exactly at the cap passes. The cap defaults to 0.80.

U and T are the same letter (RNA is searched as DNA). IUPAC ambiguity codes are
accepted; MMseqs2 scores them as unknown residues. MMseqs2 does not treat references
as circular, so a rotated copy of a circular reference is split into two hits.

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


def find_near_copies(
    designs: list[str],
    references: list[str],
    alphabet: Alphabet,
    max_identity: float = DEFAULT_MAX_IDENTITY,
    *,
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
    targets = [_normalize(s, alphabet) for s in references]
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
            q, t, nident, alnlen, qstart, qend, qlen, tstart, tend, tlen = map(int, line.split("\t"))
            if qlen != len(queries[q]):
                raise ValueError(f"MMseqs2 query length {qlen} differs from design {q} ({len(queries[q])})")
            hit = CopyHit(
                reference_index=t,
                identity=nident / alnlen,
                query_coverage=(abs(qend - qstart) + 1) / qlen,
                target_coverage=(abs(tend - tstart) + 1) / tlen,
            )
            counted = max(hit.query_coverage, hit.target_coverage) >= MIN_COVERAGE - _TOLERANCE
            if counted and (best[q] is None or hit.identity > best[q].identity):
                best[q] = hit
    return [CopyResult(passes=hit is None or hit.identity <= max_identity + _TOLERANCE, nearest=hit) for hit in best]
