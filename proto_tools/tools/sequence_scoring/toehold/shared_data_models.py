"""Shared sequence validation for the toehold switch predictors."""

from typing import Any


def as_list(value: Any, what: str) -> list[Any]:
    """Normalize a single sequence to a one-item batch."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return list(value)
    raise ValueError(f"{what} must be a sequence or a list of sequences")


def normalize_dna(sequences: list[str], length: int, what: str) -> list[str]:
    """Uppercase, convert U to T, and require A/C/G/T sequences of exactly ``length`` nt."""
    normalized = []
    for index, sequence in enumerate(sequences):
        seq = sequence.strip().upper().replace("U", "T")
        invalid = sorted(set(seq) - set("ACGT"))
        if invalid:
            raise ValueError(f"{what}[{index}] contains characters outside A/C/G/T/U: {invalid}")
        if len(seq) != length:
            raise ValueError(f"{what}[{index}] is {len(seq)} nt; the model reads exactly {length} nt")
        normalized.append(seq)
    return normalized
