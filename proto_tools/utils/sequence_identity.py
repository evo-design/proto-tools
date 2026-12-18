"""proto_tools/utils/sequence_identity.py.

Sequence identity and near-copy rules for novelty checks of designed sequences.

Canonical rule:

- Identity is the number of identical columns divided by the number of columns
  (gap columns included) of the best-scoring local alignment.
- A local hit counts as a near-copy candidate only when its aligned span covers
  at least ``min_coverage`` (0.8) of the design or of the reference. A padded
  copy covers the reference and a trimmed copy covers the design, so both count.
- A design passes at ``max_identity`` when no counted hit has identity above it
  (equality passes).
- Union coverage flags a chimera: the fraction of design positions covered by
  local hits above ``max_identity``, pooled across all references.

Alignment uses Biopython ``PairwiseAligner`` in local mode with EMBOSS ``water``
default scoring: EDNAFULL-style match 5 / mismatch -4 for nucleotides, BLOSUM62
for proteins, gap open 10 and extend 0.5. ``N`` (nucleotides) and ``X``
(proteins) never count as identical. When several alignments share the best
score, the first one Biopython returns is used.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from Bio.Align import PairwiseAligner, substitution_matrices

Alphabet = Literal["dna", "rna", "protein"]

MIN_COVERAGE = 0.8
MIN_UNION_COVERAGE = 0.8

_NUCLEOTIDES = "ACGTN"
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
_BLOSUM62_LETTERS = set("ARNDCQEGHILKMFPSTWYVBZX*")
_UNKNOWN = {"N", "X"}
_TOLERANCE = 1e-9


@dataclass(frozen=True)
class LocalHit:
    """Best local alignment of a query (design) against one target (reference).

    Attributes:
        identity (float): Identical columns divided by alignment columns, gap columns included.
        query_coverage (float): Aligned query span divided by the query length.
        target_coverage (float): Aligned target span divided by the target length.
        query_start (int): 0-based start of the aligned span on the forward query.
        query_end (int): 0-based exclusive end of the aligned span on the forward query.
        target_start (int): 0-based start of the aligned span on the target.
        target_end (int): 0-based exclusive end of the aligned span on the target (for a circular
            target it can exceed the target length when the span wraps the origin).
        strand (str): ``+`` when the query aligned as given, ``-`` for its reverse complement.
    """

    identity: float
    query_coverage: float
    target_coverage: float
    query_start: int
    query_end: int
    target_start: int
    target_end: int
    strand: str


@dataclass(frozen=True)
class NearCopyResult:
    """Canonical near-copy verdict of a design against a reference set.

    Attributes:
        passes (bool): True when no counted hit has identity above ``max_identity``.
        hit (LocalHit | None): Counted hit with the highest identity, or None when no hit counts.
        reference_index (int | None): Index of that hit's reference in the input list.
    """

    passes: bool
    hit: LocalHit | None
    reference_index: int | None


@dataclass(frozen=True)
class UnionCoverage:
    """Pooled coverage of a design by local hits above the identity cap.

    Attributes:
        fraction (float): Fraction of design positions covered by at least one such hit.
        flagged (bool): True when ``fraction`` is at least ``MIN_UNION_COVERAGE``.
    """

    fraction: float
    flagged: bool


def normalize_sequence(sequence: str, alphabet: Alphabet) -> str:
    """Upper-case a sequence and write nucleotides in DNA letters (U becomes T).

    Args:
        sequence (str): Sequence to normalize.
        alphabet (Alphabet): ``dna``, ``rna`` or ``protein``.

    Returns:
        str: Normalized sequence.

    Raises:
        ValueError: If the sequence is empty, the alphabet is unknown, or a letter is not
            allowed (nucleotides: ACGTUN; proteins: the BLOSUM62 letters).
    """
    if not sequence:
        raise ValueError("Empty sequence")
    sequence = sequence.upper()
    if alphabet in ("dna", "rna"):
        sequence = sequence.replace("U", "T")
        allowed = set(_NUCLEOTIDES)
    elif alphabet == "protein":
        allowed = _BLOSUM62_LETTERS
    else:
        raise ValueError(f"Unknown alphabet {alphabet!r}; expected 'dna', 'rna' or 'protein'")
    invalid = sorted(set(sequence) - allowed)
    if invalid:
        raise ValueError(f"Letters {invalid} are not valid for alphabet {alphabet!r}")
    return sequence


# Alignment scoring. Pending decision: EMBOSS water defaults (below) over-extend local alignments into unrelated
# flanking sequence, which dilutes the identity of an embedded copy (see the feat/sequence-identity hand-off).
NUCLEOTIDE_SCORING = {"match": 5.0, "mismatch": -4.0, "open_gap": -10.0, "extend_gap": -0.5}
PROTEIN_SCORING = {"matrix": "BLOSUM62", "open_gap": -10.0, "extend_gap": -0.5}


@lru_cache(maxsize=8)
def _build_aligner(nucleotide: bool, scoring: tuple) -> PairwiseAligner:
    params = dict(scoring)
    if nucleotide:
        matrix = substitution_matrices.Array(alphabet=_NUCLEOTIDES, dims=2)
        for a in _NUCLEOTIDES:
            for b in _NUCLEOTIDES:
                matrix[a, b] = params["match"] if a == b and a != "N" else params["mismatch"]
    else:
        matrix = substitution_matrices.load(params["matrix"])
    return PairwiseAligner(
        mode="local",
        substitution_matrix=matrix,
        open_gap_score=params["open_gap"],
        extend_gap_score=params["extend_gap"],
    )


def _aligner(nucleotide: bool) -> PairwiseAligner:
    scoring = NUCLEOTIDE_SCORING if nucleotide else PROTEIN_SCORING
    return _build_aligner(nucleotide, tuple(sorted(scoring.items())))


def _best_hit(query: str, target: str, nucleotide: bool, strand: str, circular: bool) -> LocalHit | None:
    length = len(target)
    if circular:  # a rotated copy of a circular reference is contiguous in the doubled reference
        target = target + target
    aligner = _aligner(nucleotide)
    if aligner.score(query, target) <= 0:
        return None
    alignment = aligner.align(query, target)[0]
    target_blocks, query_blocks = alignment.aligned[1], alignment.aligned[0]
    identical = aligned = 0
    for (q0, q1), (t0, _) in zip(query_blocks, target_blocks, strict=True):
        aligned += q1 - q0
        identical += sum(
            a == b and a not in _UNKNOWN for a, b in zip(query[q0:q1], target[t0 : t0 + q1 - q0], strict=True)
        )
    q_start, q_end = int(query_blocks[0][0]), int(query_blocks[-1][1])
    t_start, t_end = int(target_blocks[0][0]), int(target_blocks[-1][1])
    columns = aligned + (q_end - q_start - aligned) + (t_end - t_start - aligned)
    if strand == "-":  # report the span on the forward design
        q_start, q_end = len(query) - q_end, len(query) - q_start
    if circular:  # report the start on the original reference; the end may then pass its length
        t_start, t_end = t_start % length, t_start % length + (t_end - t_start)
    return LocalHit(
        identity=float(identical / columns),
        query_coverage=(q_end - q_start) / len(query),
        target_coverage=min(1.0, (t_end - t_start) / length),
        query_start=q_start,
        query_end=q_end,
        target_start=t_start,
        target_end=t_end,
        strand=strand,
    )


def _strand_hits(
    design: str, reference: str, alphabet: Alphabet, both_strands: bool, circular: bool = False
) -> list[LocalHit]:
    nucleotide = alphabet != "protein"
    if both_strands and not nucleotide:
        raise ValueError("both_strands applies to nucleotide alphabets only")
    queries = [("+", design)]
    if both_strands:
        queries.append(("-", design.translate(_COMPLEMENT)[::-1]))
    hits = [_best_hit(query, reference, nucleotide, strand, circular) for strand, query in queries]
    return [hit for hit in hits if hit is not None]


def local_identity(
    design: str, reference: str, alphabet: Alphabet, *, both_strands: bool = False, circular: bool = False
) -> LocalHit | None:
    """Best local alignment of a design against one reference.

    Args:
        design (str): Designed sequence (the alignment query).
        reference (str): Reference sequence (the alignment target).
        alphabet (Alphabet): ``dna``, ``rna`` (U and T are equivalent) or ``protein``.
        both_strands (bool): Also align the design's reverse complement (nucleotides only) and
            return the higher-identity strand.
        circular (bool): Treat the reference as circular (a plasmid), so a rotated copy aligns
            as one contiguous hit; reference coverage is capped at 1.

    Returns:
        LocalHit | None: The hit, or None when no positive-scoring alignment exists.
    """
    design, reference = normalize_sequence(design, alphabet), normalize_sequence(reference, alphabet)
    hits = _strand_hits(design, reference, alphabet, both_strands, circular)
    return max(hits, key=lambda hit: hit.identity, default=None)


def _check_cap(max_identity: float) -> None:
    if not 0 <= max_identity <= 1:
        raise ValueError(f"max_identity must be a fraction in [0, 1], got {max_identity}")


def nearest_copy(
    design: str,
    references: list[str],
    alphabet: Alphabet,
    max_identity: float,
    *,
    both_strands: bool = False,
    circular: bool = False,
    min_coverage: float = MIN_COVERAGE,
) -> NearCopyResult:
    """Apply the canonical near-copy rule against every reference.

    A hit counts when it covers at least ``min_coverage`` of the design or of the
    reference. The design passes when no counted hit has identity above
    ``max_identity``.

    Args:
        design (str): Designed sequence.
        references (list[str]): Reference sequences (shown examples and/or a pool).
        alphabet (Alphabet): ``dna``, ``rna`` or ``protein``.
        max_identity (float): Identity cap as a fraction (a question's 80% is 0.8).
        both_strands (bool): Also align the design's reverse complement (nucleotides only).
        circular (bool): Treat every reference as circular (see ``local_identity``).
        min_coverage (float): Coverage of either sequence a hit needs to count.

    Returns:
        NearCopyResult: Pass/fail and the counted hit with the highest identity.
    """
    _check_cap(max_identity)
    design = normalize_sequence(design, alphabet)
    best: tuple[LocalHit, int] | None = None
    for index, raw in enumerate(references):
        reference = normalize_sequence(raw, alphabet)
        for hit in _strand_hits(design, reference, alphabet, both_strands, circular):
            counted = max(hit.query_coverage, hit.target_coverage) >= min_coverage - _TOLERANCE
            if counted and (best is None or hit.identity > best[0].identity):
                best = (hit, index)
    if best is None:
        return NearCopyResult(passes=True, hit=None, reference_index=None)
    return NearCopyResult(passes=best[0].identity <= max_identity + _TOLERANCE, hit=best[0], reference_index=best[1])


def union_coverage(
    design: str,
    references: list[str],
    alphabet: Alphabet,
    max_identity: float,
    *,
    min_hit_length: int,
    both_strands: bool = False,
    circular: bool = False,
) -> UnionCoverage:
    """Fraction of the design covered by local hits above the identity cap, pooled across references.

    Each reference (and strand) contributes its best local alignment when that
    alignment's identity exceeds ``max_identity`` and its design span has at least
    ``min_hit_length`` positions. Only the best alignment per reference and strand is
    used, so a design built from two pieces of the same reference is covered by one
    piece only.

    Args:
        design (str): Designed sequence.
        references (list[str]): Reference sequences, pooled.
        alphabet (Alphabet): ``dna``, ``rna`` or ``protein``.
        max_identity (float): Identity cap as a fraction; only hits above it contribute.
        min_hit_length (int): Shortest design span a hit needs to contribute. Short local hits
            above the cap occur by chance, so pooling many references needs this floor.
        both_strands (bool): Also align the design's reverse complement (nucleotides only).
        circular (bool): Treat every reference as circular (see ``local_identity``).

    Returns:
        UnionCoverage: Covered fraction, and whether it reaches ``MIN_UNION_COVERAGE``.
    """
    _check_cap(max_identity)
    if min_hit_length < 1:
        raise ValueError(f"min_hit_length must be at least 1, got {min_hit_length}")
    design = normalize_sequence(design, alphabet)
    covered = bytearray(len(design))
    for raw in references:
        reference = normalize_sequence(raw, alphabet)
        for hit in _strand_hits(design, reference, alphabet, both_strands, circular):
            if hit.identity > max_identity + _TOLERANCE and hit.query_end - hit.query_start >= min_hit_length:
                covered[hit.query_start : hit.query_end] = b"\x01" * (hit.query_end - hit.query_start)
    fraction = sum(covered) / len(design)
    return UnionCoverage(fraction=fraction, flagged=fraction >= MIN_UNION_COVERAGE - _TOLERANCE)
