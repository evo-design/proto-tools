"""Standalone toehold switch runner: one-hot encode switches and run the published Keras models."""

import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)

# Model name -> file under the weights dir. setup.sh downloads each file.
MODELS = {
    "valeri": "final_trained_model.h5",
    "angenentmari_cnn": "model_CNN_OneHot_Regression_148nt.h5",
    "angenentmari_mlp": "model_MLP_OneHot_Regression_148nt.h5",
}
# Valeri et al. reload the weights file after load_model (fig2 notebooks); it holds the same weights.
VALERI_WEIGHTS = "final_trained_model_weights.h5"
# Both papers one-hot over the sorted alphabet A, C, G, T: pysster's One_Hot_Encoder(sorted("ATCG"))
# for Valeri, and a per-sequence LabelEncoder + OneHotEncoder (sorted labels) for Angenent-Mari,
# which is the same encoding for any sequence that contains all four bases.
_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}
_models: dict[str, Any] = {}


def _load(name: str) -> Any:
    if name not in _models:
        from tensorflow import keras

        weights_dir = require_weights_dir("toehold")
        logger.update_status(f"Loading toehold model {name}")
        model = keras.models.load_model(os.path.join(weights_dir, MODELS[name]), compile=False)
        if name == "valeri":
            model.load_weights(os.path.join(weights_dir, VALERI_WEIGHTS))
        _models[name] = model
    return _models[name]


def encode(sequences: list[str]) -> Any:
    """One-hot encode equal-length A/C/G/T sequences as (n, length, 4) float32."""
    import numpy as np

    encoded = np.zeros((len(sequences), len(sequences[0]), 4), dtype="float32")
    for row, sequence in enumerate(sequences):
        for column, base in enumerate(sequence):
            encoded[row, column, _INDEX[base]] = 1.0
    return encoded


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Return per-sequence predictions: [on, off] for Valeri, [on, off, on_off] for Angenent-Mari."""
    import numpy as np

    operation = input_dict["operation"]
    if operation == "valeri":
        name = "valeri"
    elif operation == "angenentmari":
        name = f"angenentmari_{input_dict['model_checkpoint']}"
    else:
        raise ValueError(f"Unknown toehold operation: {operation!r}")
    outputs = _load(name).predict(encode(input_dict["sequences"]), batch_size=256, verbose=0)
    # Valeri's model has two single-unit heads (on_output, off_output); Angenent-Mari's has one 3-unit head.
    stacked = np.concatenate(outputs, axis=1) if isinstance(outputs, list) else np.asarray(outputs)
    return {"predictions": [[float(value) for value in row] for row in stacked]}


def to_device(device: str) -> dict[str, Any]:
    """Confirm CPU placement for the model runner."""
    del device
    return {"success": True, "device": "cpu"}


def get_memory_stats() -> dict[str, Any]:
    """Report that GPU memory accounting is inapplicable."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        request = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(request), handle)
