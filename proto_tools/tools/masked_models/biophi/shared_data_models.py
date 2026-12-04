"""Shared BioPhi inputs and numbering settings."""

from typing import Any, Literal

from pydantic import field_validator

from proto_tools.entities.antibody import Antibody
from proto_tools.utils import BaseConfig, BaseToolInput, ConfigField, InputField
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS

# abnumber (ANARCI) numbering schemes and CDR definitions that BioPhi accepts.
NumberingScheme = Literal["kabat", "chothia", "imgt", "aho"]
CDRDefinition = Literal["kabat", "chothia", "imgt", "north"]

_STANDARD_AMINO_ACIDS = frozenset(PROTEIN_AMINO_ACIDS)


class BioPhiInput(BaseToolInput):
    """Antibody variable regions for BioPhi.

    Attributes:
        antibodies (list[Antibody]): Antibodies given as a VH and/or VL variable-region sequence.
            A single ``Antibody`` is normalized to a one-element list.
    """

    antibodies: list[Antibody] = InputField(
        title="Antibodies",
        description="Antibodies as VH and/or VL variable-region sequences.",
        min_length=1,
    )

    @field_validator("antibodies", mode="before")
    @classmethod
    def _normalize_to_list(cls, value: Any) -> Any:
        """Normalize a single antibody into a one-element list."""
        if isinstance(value, (Antibody, dict)):
            return [value]
        return value

    @field_validator("antibodies")
    @classmethod
    def _validate_alphabet(cls, antibodies: list[Antibody]) -> list[Antibody]:
        """Require the 20 standard uppercase amino acids in every chain."""
        for index, antibody in enumerate(antibodies):
            for label, sequence in (("heavy_chain", antibody.heavy_chain), ("light_chain", antibody.light_chain)):
                if sequence is None:
                    continue
                invalid = sorted(set(sequence) - _STANDARD_AMINO_ACIDS)
                if invalid:
                    raise ValueError(
                        f"antibodies[{index}].{label} has non-standard residue(s) {invalid}; "
                        "give variable-region sequences of the 20 standard uppercase amino acids"
                    )
        return antibodies


class BioPhiNumberingConfig(BaseConfig):
    """Numbering settings shared by the BioPhi tools.

    Attributes:
        scheme (NumberingScheme): ANARCI numbering scheme used to number each chain.
        cdr_definition (CDRDefinition): CDR definition used to delimit the CDRs.
    """

    scheme: NumberingScheme = ConfigField(
        default="kabat",
        title="Numbering Scheme",
        description="ANARCI numbering scheme for each chain (BioPhi default: kabat).",
    )
    cdr_definition: CDRDefinition = ConfigField(
        default="kabat",
        title="CDR Definition",
        description="CDR definition that delimits the CDRs (BioPhi default: kabat).",
    )
