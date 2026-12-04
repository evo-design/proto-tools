"""Protein property prediction tools."""

from proto_tools.tools.protein_property.deeploc2 import (
    DeepLoc2Config,
    DeepLoc2Input,
    DeepLoc2Output,
    DeepLoc2Prediction,
    run_deeploc2_predict,
)

__all__ = [
    "DeepLoc2Config",
    "DeepLoc2Input",
    "DeepLoc2Output",
    "DeepLoc2Prediction",
    "run_deeploc2_predict",
]
