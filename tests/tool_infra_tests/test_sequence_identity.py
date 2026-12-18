"""Tests for proto_tools/utils/sequence_identity.py (canonical near-copy rule)."""

import random

import pytest

from proto_tools.utils.sequence_identity import local_identity, nearest_copy, union_coverage

_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def _random(length: int, seed: int, letters: str = "ACGT") -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(letters) for _ in range(length))


def _substitute(sequence: str, positions: list[int]) -> str:
    swap = {"A": "C", "C": "G", "G": "T", "T": "A"}
    letters = list(sequence)
    for p in positions:
        letters[p] = swap[letters[p]]
    return "".join(letters)


REFERENCE = _random(100, 1)
OTHER = _random(100, 2)


def test_exact_copy_fails():
    result = nearest_copy(REFERENCE, [OTHER, REFERENCE], "dna", 0.8)
    assert not result.passes
    assert result.reference_index == 1
    assert result.hit.identity == 1.0
    assert result.hit.query_coverage == result.hit.target_coverage == 1.0


def test_padded_copy_fails():
    # The old design-length denominator gave 100 / 180 = 0.56 here and passed an 80% cap.
    design = _random(40, 3) + REFERENCE + _random(40, 4)
    result = nearest_copy(design, [REFERENCE], "dna", 0.8)
    assert not result.passes
    assert result.hit.identity == 1.0
    assert result.hit.target_coverage == 1.0
    assert result.hit.query_coverage < 0.8


def test_truncated_copy_fails():
    result = nearest_copy(REFERENCE[10:90], [REFERENCE], "dna", 0.8)
    assert not result.passes
    assert result.hit.query_coverage == 1.0
    assert result.hit.target_coverage == pytest.approx(0.8)


def test_one_edit_copy_fails():
    result = nearest_copy(_substitute(REFERENCE, [50]), [REFERENCE], "dna", 0.8)
    assert not result.passes
    assert result.hit.identity == pytest.approx(0.99)


def test_chimera_caught_only_by_union():
    design = REFERENCE[:50] + OTHER[50:]
    assert nearest_copy(design, [REFERENCE, OTHER], "dna", 0.8).passes
    union = union_coverage(design, [REFERENCE, OTHER], "dna", 0.8, min_hit_length=30)
    assert union.flagged
    assert union.fraction >= 0.95
    single = union_coverage(design, [REFERENCE], "dna", 0.8, min_hit_length=30)
    assert not single.flagged


def test_unrelated_sequence_passes():
    design = _random(100, 5)
    assert nearest_copy(design, [REFERENCE, OTHER], "dna", 0.8, both_strands=True).passes
    assert not union_coverage(design, [REFERENCE, OTHER], "dna", 0.8, min_hit_length=30).flagged


def test_short_design_copy_inside_long_reference_fails():
    long_reference = _random(300, 6)
    design = long_reference[120:140]
    result = nearest_copy(design, [long_reference], "dna", 0.8)
    assert len(design) < 30
    assert not result.passes
    assert result.hit.query_coverage == 1.0


def test_short_unrelated_design_passes():
    assert nearest_copy(_random(20, 7), [REFERENCE, OTHER], "dna", 0.8).passes


def test_identity_equal_to_cap_passes():
    reference = _random(50, 8)
    design = _substitute(reference, list(range(5, 45, 4)))  # 10 interior mismatches over 50 columns
    assert local_identity(design, reference, "dna").identity == pytest.approx(0.8)
    assert nearest_copy(design, [reference], "dna", 0.8).passes
    assert not nearest_copy(design, [reference], "dna", 0.79).passes


def test_rna_letters_match_dna_reference():
    hit = local_identity(REFERENCE.replace("T", "U").lower(), REFERENCE, "rna")
    assert hit.identity == 1.0


def test_reverse_complement_needs_both_strands():
    design = REFERENCE.translate(_COMPLEMENT)[::-1]
    assert nearest_copy(design, [REFERENCE], "dna", 0.8).passes
    result = nearest_copy(design, [REFERENCE], "dna", 0.8, both_strands=True)
    assert not result.passes
    assert result.hit.strand == "-"
    assert (result.hit.query_start, result.hit.query_end) == (0, 100)


def test_protein_padded_copy_fails():
    reference = _random(120, 9, _AMINO_ACIDS)
    design = reference + _random(60, 10, _AMINO_ACIDS)
    result = nearest_copy(design, [reference], "protein", 0.8)
    assert not result.passes
    assert result.hit.target_coverage == 1.0
    assert nearest_copy(_random(180, 11, _AMINO_ACIDS), [reference], "protein", 0.8).passes


def test_unknown_letters_never_identical():
    assert local_identity("NNNNNNNN", "NNNNNNNN", "dna") is None
    assert local_identity("XXXXXX", "XXXXXX", "protein") is None


@pytest.mark.parametrize(
    "call",
    [
        lambda: nearest_copy("ACGT", ["ACGT"], "dna", 80),
        lambda: nearest_copy("ACGJ", ["ACGT"], "dna", 0.8),
        lambda: nearest_copy("", ["ACGT"], "dna", 0.8),
        lambda: nearest_copy("MKV", ["MKV"], "protein", 0.8, both_strands=True),
        lambda: union_coverage("ACGT", ["ACGT"], "dna", 0.8, min_hit_length=0),
    ],
    ids=["percent-cap", "bad-letter", "empty", "protein-strands", "zero-floor"],
)
def test_invalid_input_raises(call):
    with pytest.raises(ValueError):
        call()


def test_rotated_copy_of_circular_reference():
    plasmid = _random(300, 12)
    rotated = plasmid[200:] + plasmid[:200]
    assert nearest_copy(rotated, [plasmid], "dna", 0.8).passes  # linear: each half covers < 0.8
    result = nearest_copy(rotated, [plasmid], "dna", 0.8, circular=True)
    assert not result.passes
    assert result.hit.target_coverage == 1.0
    assert result.hit.target_start == 200


def test_padded_rotated_copy_of_circular_reference():
    plasmid = _random(300, 13)
    design = _random(120, 14) + plasmid[100:] + plasmid[:100]
    result = nearest_copy(design, [plasmid], "dna", 0.8, both_strands=True, circular=True)
    assert not result.passes
    assert result.hit.target_coverage == 1.0
    assert result.hit.query_coverage < 0.8
