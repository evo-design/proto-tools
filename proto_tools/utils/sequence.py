"""proto_tools/utils/sequence.py.

Sequence validation, detection, and ID resolution utilities.
"""

import logging
from collections.abc import Collection
from typing import Any, Literal, get_args

# ============================================================================
# Sequence Constants
# ============================================================================

# Valid characters for different sequence types
DNA_NUCLEOTIDES = "ACGT"
RNA_NUCLEOTIDES = "ACGU"

# Source of truth for the 20 canonical amino acids vocabulary on the parent process side.
# ``standalone_helpers/vocabulary.py`` holds the worker copy, and
# ``tests/style_consistency_tests/test_vocabulary_consistency.py`` pins the two together.
AminoAcid = Literal["A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y"]
PROTEIN_AMINO_ACIDS = "".join(get_args(AminoAcid))


_PROTEIN_AA_INDEX = {aa: i for i, aa in enumerate(PROTEIN_AMINO_ACIDS)}


def normalize_excluded_amino_acids(value: Any) -> Any:
    """Deduplicate an ``excluded_amino_acids`` config value and fold an empty list to ``None``.

    Use as a ``mode="before"`` field validator. The ``list[AminoAcid]`` annotation
    then rejects values that are not uppercase canonical codes. Preserve case
    because lowercase represents DNA bases in a mixed protein/DNA alphabet.
    For example, ``["c"]`` is rejected rather than read as cysteine.

    Args:
        value (Any): Raw field value.

    Returns:
        Any: ``None`` for ``None`` or an empty list, else the deduplicated list.

    Raises:
        ValueError: If every canonical amino acid is excluded.
    """
    if not isinstance(value, list):
        return value
    if not value:
        return None
    normalized = list(dict.fromkeys(value))
    if set(PROTEIN_AMINO_ACIDS) <= set(normalized):
        raise ValueError("excluded_amino_acids cannot exclude all 20 canonical amino acids")
    return normalized


def one_hot_protein_logits(sequence: str, *, sharpness: float = 20.0) -> list[list[float]]:
    """One-hot encode a protein sequence as logits (L x 20) in ``PROTEIN_AMINO_ACIDS`` order.

    The default ``sharpness=20.0`` makes a downstream softmax approximately
    one-hot. Use a smaller value, such as ``2.0``, for a biased starting
    distribution that is not saturated.

    Args:
        sequence (str): Protein sequence; each character must be in ``PROTEIN_AMINO_ACIDS``.
        sharpness (float): Value placed on the one-hot column; all other columns are 0.

    Returns:
        list[list[float]]: Logits matrix with shape ``(len(sequence), 20)``.

    Raises:
        ValueError: If a character is not one of the 20 canonical amino acids. ``X`` is the
            common case: a designed sequence carries it where a model preserved a residue it
            could not read, and an unknown residue has no one-hot column to set.
    """
    unknown = sorted({aa for aa in sequence if aa not in _PROTEIN_AA_INDEX})
    if unknown:
        first = next(i for i, aa in enumerate(sequence, start=1) if aa in set(unknown))
        raise ValueError(
            f"one_hot_protein_logits cannot encode {unknown} (first at position {first}); only "
            f"the 20 canonical amino acids have a column. 'X' marks a residue with no canonical "
            "identity, such as one a structure parser preserved without designing it, so there "
            "is no distribution to seed there."
        )
    n = len(PROTEIN_AMINO_ACIDS)
    rows: list[list[float]] = []
    for aa in sequence:
        row = [0.0] * n
        row[_PROTEIN_AA_INDEX[aa]] = sharpness
        rows.append(row)
    return rows


def calculate_gc_content(sequence: str) -> float:
    """Calculate the GC content percentage of a DNA/RNA sequence.

    Args:
        sequence (str): DNA or RNA sequence string.

    Returns:
        float: GC content as a percentage (0-100).
    """
    if not sequence:
        return 0.0

    sequence_upper = sequence.upper()
    gc_count = sequence_upper.count("G") + sequence_upper.count("C")
    return 100.0 * gc_count / len(sequence)


def format_sequence_for_error(sequence: str, max_len: int = 32) -> str:
    """Truncate a sequence for display in error messages.

    Args:
        sequence (str): The sequence to format.
        max_len (int): Maximum number of characters to keep before truncating.

    Returns:
        str: The sequence unchanged, or its first ``max_len`` characters with a
            trailing ``...`` if it is longer.
    """
    if len(sequence) <= max_len:
        return sequence
    return f"{sequence[:max_len]}..."


def resolve_sequence_ids(sequences: list[str], ids: list[str] | None) -> list[str]:
    """Resolve sequence identifiers, using provided IDs or generating defaults.

    Args:
        sequences (list[str]): List of sequences to generate IDs for.
        ids (list[str] | None): Optional list of user-provided sequence identifiers.

    Returns:
        list[str]: List of sequence identifiers (provided IDs or seq_0, seq_1, ...).

    Raises:
        ValueError: If ids length doesn't match sequences length.
    """
    if ids is not None:
        if len(ids) != len(sequences):
            raise ValueError(
                f"resolve_sequence_ids: ids length ({len(ids)}) != sequences length ({len(sequences)}); "
                f"pass ids=None to auto-generate seq_0, seq_1, ..."
            )
        return ids
    return [f"seq_{i}" for i in range(len(sequences))]


def validate_positions_list(
    positions: list[int],
    *,
    label: str = "positions",
    logger_obj: logging.Logger | None = None,
) -> list[int]:
    """Validate a 1-indexed positions list and return it deduped.

    Args:
        positions (list[int]): Candidate 1-indexed positions.
        label (str): Prefix for error / warning messages, typically the field name.
        logger_obj (logging.Logger | None): When provided, dedup actions log a
            warning here. ``None`` suppresses the warning.

    Returns:
        list[int]: Deduped, order-preserving copy of ``positions``.

    Raises:
        ValueError: If ``positions`` is empty or contains a value ``< 1``.
    """
    if not positions:
        raise ValueError(f"{label}: position list cannot be empty")
    # bool is a subclass of int in Python, so [True, False] would otherwise
    # slip through and get reported as "got invalid [False]" — reject up front.
    bool_values = [p for p in positions if isinstance(p, bool)]
    if bool_values:
        raise ValueError(
            f"{label}: positions must be int, not bool; got {bool_values}",
        )
    invalid = [p for p in positions if p < 1]
    if invalid:
        raise ValueError(
            f"{label}: positions must be >= 1 (1-indexed); got invalid {invalid}",
        )
    unique = list(dict.fromkeys(positions))
    if logger_obj is not None and len(unique) < len(positions):
        logger_obj.warning(
            "%s: dropped %d duplicate position(s) (%d -> %d unique).",
            label,
            len(positions) - len(unique),
            len(positions),
            len(unique),
        )
    return unique


# ============================================================================
# Sequence Validation
# ============================================================================


def _return_invalid_chars(sequence: str, valid_chars: set[str]) -> set[str]:
    """Return the invalid characters in a sequence given a set of valid characters.

    Args:
        sequence (str): The sequence string to validate.
        valid_chars (set[str]): The set of valid characters.

    Returns:
        set[str]: The set of invalid characters.
    """
    return set(sequence) - valid_chars


def return_invalid_dna_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Helper function that returns the invalid characters in a DNA sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default DNA characters.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = DNA_NUCLEOTIDES + additional_valid_chars
    return _return_invalid_chars(sequence, set(valid_chars))


def return_invalid_rna_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Helper function that returns the invalid characters in a RNA sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default RNA characters.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = RNA_NUCLEOTIDES + additional_valid_chars
    return _return_invalid_chars(sequence, set(valid_chars))


def return_invalid_nucleotide_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Return the invalid characters in a nucleotide sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default nucleotide characters.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = DNA_NUCLEOTIDES + RNA_NUCLEOTIDES + additional_valid_chars
    return _return_invalid_chars(sequence, set(valid_chars))


def return_invalid_protein_chars(
    sequence: str,
    additional_valid_chars: str | None = None,
) -> set[str]:
    """Return the invalid characters in a protein sequence.

    Args:
        sequence (str): The sequence string to validate.
        additional_valid_chars (str | None): Additional valid characters to add to the default protein amino acids.

    Returns:
        Set[str]: The set of invalid characters.
    """
    if additional_valid_chars is None:
        additional_valid_chars = ""

    valid_chars = PROTEIN_AMINO_ACIDS + additional_valid_chars
    return _return_invalid_chars(sequence, set(valid_chars))


def check_guide_context(index: int, sequence: str, length: int) -> str:
    """Uppercase a guide target context, read U as T, and check its length and alphabet.

    Args:
        index (int): Position of the context in the batch, for error messages.
        sequence (str): Raw context.
        length (int): Required context length.

    Returns:
        str: The normalized context.

    Raises:
        ValueError: If the context has the wrong length or a non-ACGT base.
    """
    context = sequence.upper().replace("U", "T")
    if len(context) != length:
        raise ValueError(f"sequences[{index}] must be exactly {length} nt; got {len(context)}")
    invalid = sorted(set(context) - set(DNA_NUCLEOTIDES))
    if invalid:
        raise ValueError(f"sequences[{index}] contains non-canonical bases: {invalid}")
    return context


def check_spcas9_contexts(sequences: list[str]) -> list[str]:
    """Normalize and check 30-nt SpCas9 target contexts.

    Each context is a 4-nt upstream flank, a 20-nt protospacer, an NGG PAM and a
    3-nt downstream flank, the layout Rule Set 3, DeepSpCas9 and CRISPRon take.

    Args:
        sequences (list[str]): Raw contexts.

    Returns:
        list[str]: Uppercase DNA contexts, in input order.

    Raises:
        ValueError: If a context is not 30 nt of ACGT with GG at positions 25-27.
    """
    normalized = []
    for index, sequence in enumerate(sequences):
        context = check_guide_context(index, sequence, 30)
        if context[25:27] != "GG":
            raise ValueError(f"sequences[{index}] must contain an NGG PAM at positions 25-27")
        normalized.append(context)
    return normalized


def detect_sequence_type(sequence: str, allowed_types: Collection[str] | None = None) -> str:
    """Determine the sequence type from its characters.

    Starts with more specific sequence types (less characters allowed) and works
    its way down to the least specific. Returns "unknown" if the sequence type
    cannot be determined.

    Note that there are ambiguous cases (e.g., "CCCCCC" could be DNA, RNA, protein, or
    ligand SMILES). Detection checks DNA, RNA, protein, then ligand. The protein
    alphabet contains every DNA base, so every DNA sequence also validates as
    protein. Pass ``allowed_types`` to limit detection to the relevant types (e.g. a protein-only tool detects "GATTACA" as protein).

    Args:
        sequence (str): The sequence string to detect the type of.
        allowed_types (Collection[str] | None): Candidate types to consider, in the
            usual priority order. ``None`` considers all types (default behavior).

    Returns:
       str: The type of the sequence ("dna", "rna", "protein", "ligand", or "unknown").
    """

    def allowed(type_name: str) -> bool:
        return allowed_types is None or type_name in allowed_types

    # DNA
    if allowed("dna") and not return_invalid_dna_chars(sequence, additional_valid_chars="N"):
        return "dna"

    # RNA
    if allowed("rna") and not return_invalid_rna_chars(sequence, additional_valid_chars="TN"):
        return "rna"

    # Protein
    if allowed("protein") and not return_invalid_protein_chars(sequence, additional_valid_chars="X*"):
        return "protein"

    # Ligand/SMILES
    if allowed("ligand"):
        from proto_tools.utils.chemistry import validate_smiles

        if validate_smiles(sequence, verbose=False):
            return "ligand"

    # Otherwise, return unknown
    return "unknown"
