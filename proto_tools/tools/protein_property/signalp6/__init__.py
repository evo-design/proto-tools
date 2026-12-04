"""SignalP 6.0 signal peptide prediction toolkit."""

from proto_tools.tools.protein_property.signalp6.signalp6_predict import (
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
