"""Tests for proto_tools/utils/sequence_identity.py (MMseqs2 near-copy rule).

These run the MMseqs2 binary of the mmseqs2 toolkit env, so they are marked ``uses_env``.
"""

import random
import shutil

import pytest

from proto_tools.utils.proto_home import get_proto_home
from proto_tools.utils.sequence_identity import find_near_copies

pytestmark = pytest.mark.uses_env

_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


@pytest.fixture(scope="module")
def mmseqs() -> str:
    env_binary = get_proto_home() / "proto_tool_envs" / "mmseqs2_env" / "bin" / "mmseqs"
    binary = str(env_binary) if env_binary.exists() else shutil.which("mmseqs")
    assert binary, f"No MMseqs2 binary at {env_binary} or on PATH; build the mmseqs2 toolkit env first"
    return binary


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


def _one(mmseqs, design, references, alphabet="dna", **kwargs):
    return find_near_copies([design], references, alphabet, binary=mmseqs, **kwargs)[0]


def test_exact_copy_fails(mmseqs):
    result = _one(mmseqs, REFERENCE, [OTHER, REFERENCE])
    assert not result.passes
    assert result.nearest.reference_index == 1
    assert result.nearest.identity == 1.0


def test_padded_copy_fails(mmseqs):
    result = _one(mmseqs, _random(40, 3) + REFERENCE + _random(40, 4), [REFERENCE])
    assert not result.passes
    assert result.nearest.target_coverage == 1.0
    assert result.nearest.query_coverage < 0.8


def test_truncated_copy_fails(mmseqs):
    result = _one(mmseqs, REFERENCE[10:90], [REFERENCE])
    assert not result.passes
    assert result.nearest.query_coverage == 1.0


def test_one_edit_copy_fails(mmseqs):
    result = _one(mmseqs, _substitute(REFERENCE, [50]), [REFERENCE])
    assert not result.passes
    assert result.nearest.identity == pytest.approx(0.99)


def test_unrelated_sequence_passes(mmseqs):
    assert _one(mmseqs, _random(100, 5), [REFERENCE, OTHER]).passes


def test_identity_equal_to_cap_passes(mmseqs):
    reference = REFERENCE[:50]
    design = _substitute(reference, list(range(5, 45, 4)))  # 10 interior mismatches over 50 columns
    result = _one(mmseqs, design, [reference])
    assert result.nearest.identity == pytest.approx(0.8)
    assert result.passes
    assert not _one(mmseqs, design, [reference], max_identity=0.79).passes


def test_u_and_t_are_the_same_letter(mmseqs):
    assert not _one(mmseqs, REFERENCE.replace("T", "U"), [REFERENCE], "rna").passes


def test_reverse_complement_fails(mmseqs):
    assert not _one(mmseqs, REFERENCE.translate(_COMPLEMENT)[::-1], [REFERENCE]).passes


@pytest.mark.parametrize("length", [20, 25, 30])
def test_short_copies_found(mmseqs, length):
    long_reference = _random(300, 6)
    assert not _one(mmseqs, long_reference[120 : 120 + length], [long_reference]).passes  # inside a long reference
    short_reference = REFERENCE[:length]
    assert not _one(mmseqs, short_reference, [short_reference]).passes
    assert not _one(mmseqs, _substitute(short_reference, [length // 2]), [short_reference]).passes
    assert not _one(mmseqs, "ACGTA" + short_reference + "TGCAT", [short_reference]).passes  # padded


@pytest.mark.parametrize("positions", [[5, 13, 21], [2, 10, 18, 26]], ids=["3-edits", "4-edits"])
def test_short_near_copy_with_edits_fails(mmseqs, positions):
    short_reference = REFERENCE[:30]
    design = _substitute(short_reference, positions)
    result = _one(mmseqs, design, [short_reference])
    assert not result.passes
    assert result.nearest.identity == pytest.approx(1 - len(positions) / 30)
    assert result.nearest.query_coverage == 1.0
    long_reference = _random(300, 13)
    assert not _one(mmseqs, _substitute(long_reference[100:130], positions), [long_reference]).passes


def test_shared_motif_is_not_a_copy(mmseqs):
    motif = _random(20, 14)
    design = _random(500, 15) + motif + _random(500, 16)
    reference = _random(400, 17) + motif + _random(600, 18)
    assert _one(mmseqs, design, [reference]).passes


PLASMID = _random(3000, 19)
ROTATED = PLASMID[1200:] + PLASMID[:1200]


def test_rotated_plasmid_fails_only_when_circular(mmseqs):
    assert _one(mmseqs, ROTATED, [PLASMID]).passes
    result = _one(mmseqs, ROTATED, [OTHER, PLASMID], circular=True)
    assert not result.passes
    assert result.nearest.reference_index == 1
    assert result.nearest.target_coverage == 1.0
    assert result.nearest.identity == 1.0


def test_padded_rotated_plasmid_fails_when_circular(mmseqs):
    design = _random(200, 20) + ROTATED + _random(200, 21)
    assert _one(mmseqs, design, [PLASMID]).passes
    result = _one(mmseqs, design, [PLASMID], circular=True)
    assert not result.passes
    assert result.nearest.target_coverage == 1.0
    assert not _one(mmseqs, ROTATED.translate(_COMPLEMENT)[::-1], [PLASMID], circular=True).passes


def test_short_unrelated_design_passes(mmseqs):
    assert _one(mmseqs, _random(20, 7), [REFERENCE, OTHER, _random(300, 6)]).passes


def test_ambiguity_codes_in_references(mmseqs):
    references = [REFERENCE[:50] + "R" + REFERENCE[51:], "NNNN" + OTHER + "YKMSW"]
    assert not _one(mmseqs, REFERENCE, references).passes
    assert _one(mmseqs, _random(100, 8), references).passes


def test_protein(mmseqs):
    reference = _random(120, 9, _AMINO_ACIDS)
    padded = _one(mmseqs, reference + _random(60, 10, _AMINO_ACIDS), [reference], "protein")
    assert not padded.passes
    assert padded.nearest.target_coverage == 1.0
    assert _one(mmseqs, _random(180, 11, _AMINO_ACIDS), [reference], "protein").passes


def test_batch_order_and_empty_references(mmseqs):
    results = find_near_copies([_random(100, 12), REFERENCE], [REFERENCE], "dna", binary=mmseqs)
    assert [r.passes for r in results] == [True, False]
    assert find_near_copies([REFERENCE], [], "dna", binary=mmseqs)[0].passes


@pytest.mark.parametrize(
    "designs, references, alphabet, cap",
    [([REFERENCE], [REFERENCE], "dna", 80), (["ACGJ"], [REFERENCE], "dna", 0.8), ([""], [REFERENCE], "dna", 0.8)],
    ids=["percent-cap", "bad-letter", "empty"],
)
def test_invalid_input_raises(mmseqs, designs, references, alphabet, cap):
    with pytest.raises(ValueError):
        find_near_copies(designs, references, alphabet, cap, binary=mmseqs)
