"""tests/style_consistency_tests/test_preprocess_offload_declaration.py.

A host may run a config's ``preprocess`` before the tool's own container starts, on hardware with
no GPU and no tool environment, when ``preprocess_offload_reason`` gives a reason. Offloading the
wrong preprocessing breaks the tool, so these tests pin who may give a reason.
"""

from __future__ import annotations

import pytest

from proto_tools.tools.structure_prediction.shared_data_models import Chain, Complex, ComplexMSAs
from proto_tools.tools.tool_registry import ToolRegistry
from proto_tools.utils import BaseConfig

_SPECS = ToolRegistry.list_all()
_OFFLOADABLE = [
    spec for spec in _SPECS if spec.config_model.preprocess_offload_reason is not BaseConfig.preprocess_offload_reason
]


def _defining(cls: type, name: str) -> type:
    """The class in ``cls``'s MRO whose body defines ``name``."""
    return next(base for base in cls.__mro__ if name in vars(base))


@pytest.mark.parametrize("spec", _OFFLOADABLE, ids=lambda s: s.key)
def test_no_config_offloads_preprocessing_it_did_not_declare(spec):
    """A reason covers the ``preprocess`` it was written beside, never one a subclass replaced.

    A subclass that re-overrides ``preprocess`` while inheriting its parent's reason would send its
    own, possibly GPU-bound, preprocessing to a host that cannot run it.
    """
    config = spec.config_model
    declares = _defining(config, "preprocess_offload_reason")
    defines_preprocess = _defining(config, "preprocess")
    assert issubclass(declares, defines_preprocess), (
        f"{config.__name__}.preprocess comes from {defines_preprocess.__name__}, but its offload reason comes "
        f"from {declares.__name__}, which does not know that preprocessing. Declare "
        f"preprocess_offload_reason on {defines_preprocess.__name__}."
    )


def test_the_msa_searching_tools_are_the_ones_that_offload():
    """Exactly the MSA-searching tools declare it.

    None of them waits on ColabFold on a GPU, and no preprocessing that calls a model or a tool
    environment (masking scores, pyrosetta pre-relax) is offloaded.
    """
    assert _OFFLOADABLE, "no tool declares an offload reason; the declaration is not being read"
    searching = {spec.key for spec in _SPECS if "msa_search_config" in spec.config_model.model_fields}
    assert {spec.key for spec in _OFFLOADABLE} == searching


def _searching(spec):
    """The tool's own example, with nothing supplied and the search switched on."""
    inputs = spec.example_input().model_copy(update={"msas": None})
    config = spec.config_model()
    # A copy, not a rebuild: some default checkpoints cannot search, which validation would refuse.
    if "use_msa" in spec.config_model.model_fields:
        config = config.model_copy(update={"use_msa": True})
    return config, inputs


@pytest.mark.parametrize("spec", _OFFLOADABLE, ids=lambda s: s.key)
def test_a_reason_is_given_only_when_a_search_will_run(spec):
    config, inputs = _searching(spec)
    assert config.preprocess_offload_reason(inputs) == "remote MSA search"

    supplied = inputs.model_copy(update={"msas": [ComplexMSAs(per_chain={}) for _ in inputs.complexes]})
    assert config.preprocess_offload_reason(supplied) is None, "supplied MSAs skip the search"

    dna_only = inputs.model_copy(
        update={"complexes": [Complex(chains=[Chain(sequence="ACGTACGT", entity_type="dna")])]}
    )
    assert config.preprocess_offload_reason(dna_only) is None, "only protein chains are searched"

    if "use_msa" in spec.config_model.model_fields:
        assert config.model_copy(update={"use_msa": False}).preprocess_offload_reason(inputs) is None, (
            "single-sequence mode"
        )
