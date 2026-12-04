"""Shared input model and checkpoint helpers for the DeepSTARR toolkit."""

from typing import Any

from pydantic import field_validator

from proto_tools.utils import BaseToolInput, InputField, return_invalid_dna_chars


class DeepSTARRSequencesInput(BaseToolInput):
    """DNA sequences to score with a DeepSTARR model.

    Attributes:
        sequences (list[str]): DNA sequence(s) to score. A single string is normalized to a
            one-item list. Bases are upper-cased; only A, C, G, T and N are accepted, and N is
            encoded as an all-zero one-hot row, as upstream does. The length each model needs
            (249 bp for DeepSTARR, 1,001 bp for DeepSTARR-embryo) is checked at run time.
    """

    sequences: list[str] = InputField(
        title="Sequences",
        description="DNA sequence(s) to score (A/C/G/T/N); length must match the model input.",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_sequences(cls, value: Any) -> Any:
        """Normalize a single DNA sequence to a one-item list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Upper-case each sequence and reject empty ones or non-ACGTN characters."""
        normalized = []
        for sequence in sequences:
            seq = sequence.strip().upper()
            if not seq:
                raise ValueError("Sequence cannot be empty")
            invalid = return_invalid_dna_chars(seq, additional_valid_chars="N")
            if invalid:
                raise ValueError(f"Invalid nucleotide characters in sequence: {', '.join(sorted(invalid))}")
            normalized.append(seq)
        return normalized

    def __len__(self) -> int:
        """Return the number of input sequences."""
        return len(self.sequences)


def check_sequence_lengths(sequences: list[str], expected: int, model: str) -> None:
    """Raise when any sequence differs from the fixed input length of a bundled model.

    Args:
        sequences (list[str]): Normalized input sequences.
        expected (int): Input length the model was trained on.
        model (str): Model name used in the error message.
    """
    for index, sequence in enumerate(sequences):
        if len(sequence) != expected:
            raise ValueError(f"{model} needs {expected} bp sequences; sequence {index} has {len(sequence)} bp")


def local_checkpoint_on_remote(model_checkpoint: str, bundled: frozenset[str], device: str) -> str | None:
    """Reject a local checkpoint path on a remote worker, where it doesn't exist.

    Args:
        model_checkpoint (str): A bundled model name or a local path.
        bundled (frozenset[str]): The tool's bundled model names.
        device (str): The remote device the config is dispatched to.

    Returns:
        str | None: Why the config can't run on ``device``, or ``None`` if it can.
    """
    if model_checkpoint in bundled:
        return None
    return (
        f"model_checkpoint points to a local path not available on device='{device}'. Use a bundled model "
        f"({', '.join(sorted(bundled))}), or run locally with device='cpu'."
    )
