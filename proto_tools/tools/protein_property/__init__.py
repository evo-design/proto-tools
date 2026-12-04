"""Protein property prediction tools: disorder, structure, stability, function and localization."""

from proto_tools.tools.protein_property.aiupred import (
    AIUPredPredictConfig,
    AIUPredPredictInput,
    AIUPredPrediction,
    AIUPredPredictOutput,
    AIUPredRegion,
    run_aiupred_predict,
)

__all__ = [
    "AIUPredPredictConfig",
    "AIUPredPredictInput",
    "AIUPredPredictOutput",
    "AIUPredPrediction",
    "AIUPredRegion",
    "run_aiupred_predict",
"""Protein property prediction tools."""

from proto_tools.tools.protein_property.temstapro import (
    TemStaProPredictConfig,
    TemStaProPredictInput,
    TemStaProPrediction,
    TemStaProPredictOutput,
    run_temstapro_predict,
)

__all__ = [
    "TemStaProPredictConfig",
    "TemStaProPredictInput",
    "TemStaProPredictOutput",
    "TemStaProPrediction",
    "run_temstapro_predict",
]
