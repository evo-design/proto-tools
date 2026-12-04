"""Protein property prediction tools."""

from proto_tools.tools.protein_property.s4pred import (
    S4PREDPrediction,
    S4PREDSecondaryStructureConfig,
    S4PREDSecondaryStructureInput,
    S4PREDSecondaryStructureOutput,
    run_s4pred_secondary_structure,
)

__all__ = [
    "S4PREDPrediction",
    "S4PREDSecondaryStructureConfig",
    "S4PREDSecondaryStructureInput",
    "S4PREDSecondaryStructureOutput",
    "run_s4pred_secondary_structure",
]
