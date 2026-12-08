"""Which tool calls preprocess ahead of their GPU container, and what that preprocessing produces.

A hosted predictor that searches MSAs would otherwise wait on the MSA server inside its GPU
container, paying for the GPU the whole time. Those calls run ``preprocess`` in a CPU container
first and hand the GPU only the prepared inputs (see :mod:`proto_tools.modal.handoff`).

The decision is a property of hosting, so it lives here rather than on the configs: a config
describes the science, and it should not know where its call runs. It keys on the class that
*defines* ``preprocess``, never on ``isinstance``, so a subclass that overrides ``preprocess``
with work of its own is not offloaded on the strength of a parent's table entry.
"""

from __future__ import annotations

import functools
from typing import Any

#: Why a call is offloaded. Shown in logs; one reason exists today.
REMOTE_MSA_SEARCH = "remote MSA search"


@functools.cache
def _offloaded() -> dict[type, tuple[str, ...]]:
    """Map each offloaded ``preprocess`` owner to the input fields its preprocessing produces.

    Imported lazily: the tool modules import much of the package, and this module is imported by
    the Modal client.
    """
    from proto_tools.tools.structure_dynamics.bioemu.bioemu_sample import BioEmuConfig
    from proto_tools.tools.structure_prediction.shared_data_models import MSAStructurePredictionConfig

    return {MSAStructurePredictionConfig: ("msas",), BioEmuConfig: ("msas",)}


def _owner(config_cls: type) -> type | None:
    """Return the class in ``config_cls``'s MRO whose own body defines ``preprocess``."""
    return next((klass for klass in config_cls.__mro__ if "preprocess" in vars(klass)), None)


def offloaded_fields(config_cls: type) -> tuple[str, ...] | None:
    """Return the input fields an offloaded config's preprocessing produces, or ``None``.

    Args:
        config_cls (type): A tool's config class.

    Returns:
        tuple[str, ...] | None: Field names on the tool's input, or ``None`` when its calls
            preprocess wherever they run.
    """
    owner = _owner(config_cls)
    return _offloaded().get(owner) if owner is not None else None


def offload_reason(config: Any, inputs: Any) -> str | None:
    """Say why this call should preprocess ahead of its GPU container, or ``None`` if it should not.

    Mirrors the conditions under which the MSA ``preprocess`` methods actually search: no MSAs
    supplied, MSA use enabled (BioEmu has no switch and always searches), and at least one protein
    chain to search for. A call that would not search gains nothing from a CPU stage.

    Args:
        config (Any): The call's config.
        inputs (Any): The call's inputs.

    Returns:
        str | None: The reason, or ``None``.
    """
    from proto_tools.entities.complex import Chain

    if offloaded_fields(type(config)) is None:
        return None
    if getattr(inputs, "msas", None) is not None or not getattr(config, "use_msa", True):
        return None
    for complex_ in getattr(inputs, "complexes", None) or []:
        if any(isinstance(chain, Chain) and chain.entity_type == "protein" for chain in complex_.chains):
            return REMOTE_MSA_SEARCH
    return None


@functools.cache
def offloadable_tool_keys() -> frozenset[str]:
    """Return the registry keys whose calls can preprocess ahead of their GPU container."""
    from proto_tools.tools import ToolRegistry

    return frozenset(spec.key for spec in ToolRegistry.list_all() if offloaded_fields(spec.config_model) is not None)
