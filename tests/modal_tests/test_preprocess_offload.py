"""Which calls preprocess on a CPU container ahead of their GPU call.

The decision has to agree with what ``preprocess`` actually does: a call offloaded without
searching pays for a CPU container for nothing, and a call that searches without being offloaded
waits on the MSA server with a GPU attached. So the rule is checked against the real ``preprocess``
of every tool, with only the search itself faked.
"""

from __future__ import annotations

from typing import Any

import pytest

from proto_tools.entities.complex import Chain
from proto_tools.modal.preprocess import offload_reason, offloadable_tool_keys, offloaded_fields
from proto_tools.tools import ToolRegistry
from proto_tools.tools.structure_prediction.shared_data_models import MSAStructurePredictionConfig
from proto_tools.utils import run_preprocess
from tests.modal_tests.helpers import MSA_SEARCH, FakeMSASearch

_MSA_SEARCHING = sorted(
    spec.key for spec in ToolRegistry.list_all() if "msa_search_config" in spec.config_model.model_fields
)


def test_every_tool_that_searches_msas_is_offloadable():
    assert len(_MSA_SEARCHING) >= 12
    assert sorted(offloadable_tool_keys()) == _MSA_SEARCHING


def test_a_subclass_that_overrides_preprocess_is_not_offloaded():
    class _OwnPreprocess(MSAStructurePredictionConfig):
        def preprocess(self, inputs: Any) -> Any:
            return inputs

    class _Inherits(MSAStructurePredictionConfig):
        pass

    assert offloaded_fields(_OwnPreprocess) is None
    assert offloaded_fields(_Inherits) == ("msas",)


# Config that makes each tool search, for tools whose defaults do not.
_SEARCHING_CONFIG: dict[str, dict[str, Any]] = {
    "esmfold2-prediction": {"use_msa": True, "model_checkpoint": "esmfold2"},
}


def _variants(key: str) -> list[tuple[str, Any, dict[str, Any]]]:
    """Inputs and config overrides covering each way a call can skip or need the search."""
    spec = ToolRegistry.get(key)
    searching = spec.example_input().model_copy(update={"msas": None})
    dna_only = searching.model_copy(
        update={
            "complexes": [
                searching.complexes[0].model_copy(update={"chains": [Chain(sequence="ACGTACGT", entity_type="dna")]})
            ]
        }
    )
    base = _SEARCHING_CONFIG.get(key, {})
    variants = [("searching", searching, base), ("dna-only", dna_only, base)]
    if "use_msa" in spec.config_model.model_fields:
        variants.append(("use-msa-off", searching, {**base, "use_msa": False}))
    if base:
        variants.append(("defaults", searching, {}))
    return variants


def _run(monkeypatch: pytest.MonkeyPatch, key: str, inputs: Any, overrides: dict[str, Any]) -> tuple[bool, Any, Any]:
    """Run the tool's real ``preprocess`` with the search faked; return whether it searched."""
    searched = FakeMSASearch()
    monkeypatch.setattr(MSA_SEARCH, searched)
    config = ToolRegistry.get(key).config_model(**overrides)
    prepared, prepared_config = run_preprocess(config, inputs)
    return bool(searched.calls), prepared, prepared_config


@pytest.mark.parametrize("key", _MSA_SEARCHING)
def test_a_call_is_offloaded_exactly_when_its_preprocess_searches(monkeypatch, key):
    spec = ToolRegistry.get(key)
    for name, inputs, overrides in _variants(key):
        searched, prepared, _ = _run(monkeypatch, key, inputs, overrides)
        config = spec.config_model(**overrides)
        assert (offload_reason(config, inputs) is not None) == searched, f"{key} [{name}]"
        if name == "searching":
            # Supplied MSAs skip the search, so the prepared ones make the last variant.
            searched_again, _, _ = _run(monkeypatch, key, prepared, overrides)
            assert offload_reason(config, prepared) is None
            assert not searched_again, f"{key} [supplied MSAs]"


@pytest.mark.parametrize("key", _MSA_SEARCHING)
def test_an_offloaded_preprocess_changes_only_the_fields_it_hands_on(monkeypatch, key):
    """The GPU call gets the caller's inputs with only these fields replaced, so nothing else may move."""
    spec = ToolRegistry.get(key)
    fields = offloaded_fields(spec.config_model)
    inputs = spec.example_input().model_copy(update={"msas": None})
    overrides = _SEARCHING_CONFIG.get(key, {})
    _, prepared, prepared_config = _run(monkeypatch, key, inputs, overrides)

    exclude = set(fields or ())
    assert prepared.model_dump(mode="json", exclude=exclude) == inputs.model_dump(mode="json", exclude=exclude)
    assert prepared.msas is not None
    assert prepared_config.model_dump(mode="json") == spec.config_model(**overrides).model_dump(mode="json")


def test_the_preprocess_service_manifest_is_never_read_for_drift(monkeypatch):
    """Its entries carry the GPU stage's code and environment hashes, so comparing them would misfire."""
    from proto_tools.modal import client as client_module

    services: list[str] = []
    monkeypatch.setattr(
        "proto_tools.modal.fingerprint.drift_warnings",
        lambda _key, service, **_kwargs: services.append(service) or [],
    )
    client_module._DRIFT_WARNED.clear()
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test")
    target = client_module._open_dispatch("boltz2-prediction", "dev", None)

    assert services == [target.service]
    assert "PreprocessService" not in services
