"""EternaFold RNA secondary structure prediction."""

from proto_tools.tools.structure_prediction.eternafold.eternafold_prediction import (
    ETERNAFOLD_VERSION,
    EternaFoldPairProbability,
    EternaFoldPredictionConfig,
    EternaFoldPredictionInput,
    EternaFoldPredictionOutput,
    EternaFoldResult,
    run_eternafold_prediction,
)

__all__ = [
    "ETERNAFOLD_VERSION",
    "EternaFoldPairProbability",
    "EternaFoldPredictionConfig",
    "EternaFoldPredictionInput",
    "EternaFoldPredictionOutput",
    "EternaFoldResult",
    "run_eternafold_prediction",
]
