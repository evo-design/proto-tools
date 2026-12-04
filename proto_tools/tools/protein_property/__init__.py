"""Protein property prediction tools."""

from proto_tools.tools.protein_property.signalp6 import (
    SignalP6Config,
    SignalP6Input,
    SignalP6Output,
    SignalP6Prediction,
    run_signalp6_predict,
)

__all__ = [
    "SignalP6Config",
    "SignalP6Input",
    "SignalP6Output",
    "SignalP6Prediction",
    "run_signalp6_predict",
]
