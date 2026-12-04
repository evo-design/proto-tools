"""CLEAN enzyme commission number prediction."""

from proto_tools.tools.protein_property.clean.clean_predict import (
    CLEANPredictConfig,
    CLEANPredictInput,
    CLEANPrediction,
    CLEANPredictOutput,
    ECCandidate,
    run_clean_predict,
)

__all__ = [
    "CLEANPredictConfig",
    "CLEANPredictInput",
    "CLEANPredictOutput",
    "CLEANPrediction",
    "ECCandidate",
    "run_clean_predict",
]
