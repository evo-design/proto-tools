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
