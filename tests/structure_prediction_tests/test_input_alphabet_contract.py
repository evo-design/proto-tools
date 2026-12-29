"""Every structure predictor's input refuses a residue or base its model cannot tokenise.

The rule is one validator on ``StructurePredictionInput``, read from ``PROTEIN_EXTRA_RESIDUES``, so
these tests run over every registered predictor rather than over the three that once wrote the check
by hand. The shipped examples are swept too, since a validator that refuses what we ship would fail
every notebook at once.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from proto_tools.entities.complex import Chain, Complex
from proto_tools.tools import ToolRegistry
from proto_tools.tools.structure_prediction.shared_data_models import StructurePredictionInput
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS

# Long enough to pass a predictor's own minimum, short enough to stay under every cap.
_PROTEIN = "GWSTELEKHREELKEFLKK"


def _predictor_specs():
    """Every registered tool whose input is a ``StructurePredictionInput``, which is what carries the rule.

    By the input rather than the output, so a tool that takes complexes and returns something else
    (an ensemble) is held to the same contract.
    """
    return [spec for spec in ToolRegistry.list_all() if issubclass(spec.input_model, StructurePredictionInput)]


def _ids(specs):
    return [spec.key for spec in specs]


def _protein_input(spec, sequence: str):
    """Build ``spec``'s input with one protein chain, filling any other required field from its example.

    A predictor that takes ligands gets one as well, since an affinity input needs a binder to score
    and a ligand chain is held to no residue alphabet.
    """
    chains = [Chain(sequence=sequence, entity_type="protein")]
    if "ligand" in spec.input_model.SUPPORTED_ENTITY_TYPES:
        chains.append(Chain(sequence="CCO", entity_type="ligand"))
    example = ToolRegistry.get_example_input(spec.key)
    fields = example.model_dump(mode="json") if example is not None else {}
    fields["complexes"] = [Complex(chains=chains)]
    fields.pop("msas", None)
    return spec.input_model(**fields)


@pytest.mark.parametrize("spec", _predictor_specs(), ids=_ids(_predictor_specs()))
def test_every_predictor_refuses_a_residue_outside_its_alphabet(spec) -> None:
    """No predictor here has a token for U, and an explicit entity type reaches no detector."""
    with pytest.raises(ValidationError, match="chain carrying"):
        _protein_input(spec, _PROTEIN + "U")


def test_every_non_canonical_character_is_refused() -> None:
    from proto_tools.tools.structure_prediction import ESMFold2Input

    for character in "UBZO*a":
        with pytest.raises(ValidationError, match="chain carrying"):
            ESMFold2Input(complexes=[Complex(chains=[Chain(sequence=_PROTEIN + character, entity_type="protein")])])


@pytest.mark.parametrize("spec", _predictor_specs(), ids=_ids(_predictor_specs()))
def test_the_declared_extra_residues_are_accepted(spec) -> None:
    """Canonical residues and ``PROTEIN_EXTRA_RESIDUES`` are accepted; ``X`` is refused when undeclared."""
    extra = spec.input_model.PROTEIN_EXTRA_RESIDUES
    assert set(extra).isdisjoint(PROTEIN_AMINO_ACIDS), "extras restate a canonical residue"
    for residue in ("", *extra):
        assert _protein_input(spec, _PROTEIN + residue).complexes[0].chain_sequences[0] == _PROTEIN + residue
    if "X" not in extra:
        with pytest.raises(ValidationError, match="chain carrying X"):
            _protein_input(spec, _PROTEIN + "X")


@pytest.mark.parametrize("spec", _predictor_specs(), ids=_ids(_predictor_specs()))
def test_every_shipped_example_passes_the_rule(spec) -> None:
    """A shipped example is known-good input, so the rule must accept each one unchanged."""
    example = ToolRegistry.get_example_input(spec.key)
    if example is None:
        pytest.skip(f"{spec.key} declares no example input")
    assert spec.input_model(**example.model_dump(mode="json")) is not None


def test_the_message_names_the_complex_the_chain_and_the_position() -> None:
    """A batch refused on its last chain must say which one, so a caller can fix it without bisecting."""
    from proto_tools.tools.structure_prediction import ESMFold2Input

    good = Complex(chains=[Chain(sequence=_PROTEIN, entity_type="protein")])
    bad = Complex(chains=[good.chains[0], Chain(sequence="MKU" + _PROTEIN, entity_type="protein")])
    with pytest.raises(ValidationError) as refusal:
        ESMFold2Input(complexes=[good, good, bad])
    message = str(refusal.value)
    assert "Complex 2, chain 1" in message
    assert "carrying U (first at position 3)" in message


def test_a_nucleic_chain_is_held_to_its_own_alphabet() -> None:
    """DNA takes A, C, G, T and N (no U); RNA takes A, C, G, T, U and N; protein letters fail both."""
    from proto_tools.tools.structure_prediction import Boltz2Input

    assert Boltz2Input(complexes=[Complex(chains=[Chain(sequence="ACGTN", entity_type="dna")])]) is not None
    assert Boltz2Input(complexes=[Complex(chains=[Chain(sequence="ACGUTN", entity_type="rna")])]) is not None
    with pytest.raises(ValidationError, match="dna chain carrying U"):
        Boltz2Input(complexes=[Complex(chains=[Chain(sequence="ACGU", entity_type="dna")])])
    with pytest.raises(ValidationError, match="dna chain carrying E"):
        Boltz2Input(complexes=[Complex(chains=[Chain(sequence="ACGTE", entity_type="dna")])])
