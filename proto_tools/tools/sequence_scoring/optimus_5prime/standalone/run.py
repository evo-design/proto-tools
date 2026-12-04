"""Standalone Optimus 5-Prime runner: one-hot encode 5' UTRs and predict scaled mean ribosome load."""

import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)

# Bundled checkpoint names -> (file under the weights dir, model input length). setup.sh downloads each file.
CHECKPOINTS = {
    "main": ("main_MRL_model.hdf5", 50),
    "retrained_main": ("retrained_main_MRL_model.hdf5", 50),
    "varying_length": ("Varying_length_25to100_model.hdf5", 100),
}
# Upstream one_hot_encode (modeling/training_MRL_CNN.ipynb): a, c, g, t one-hot; n is all zeros.
_ONE_HOT = {"A": (1, 0, 0, 0), "C": (0, 1, 0, 0), "G": (0, 0, 1, 0), "T": (0, 0, 0, 1), "N": (0, 0, 0, 0)}
_models: dict[str, Any] = {}


def _load(name: str) -> Any:
    if name not in _models:
        from tensorflow import keras

        filename, _ = CHECKPOINTS[name]
        logger.update_status("Loading Optimus 5-Prime model")
        _models[name] = keras.models.load_model(
            os.path.join(require_weights_dir("optimus_5prime"), filename), compile=False
        )
    return _models[name]


def encode(sequences: list[str], length: int) -> Any:
    """One-hot encode UTRs the way the upstream notebooks do.

    The 50-nt models read the first 50 nt. The varying-length model reads UTRs
    left-padded with N to 100 nt, so the 3' end stays next to the start codon
    (``(75 * 'N' + utr)[-100:]`` upstream, the same for 25-100 nt inputs).
    """
    import numpy as np

    padded = [sequence[:length] if length == 50 else ("N" * length + sequence)[-length:] for sequence in sequences]
    return np.array([[_ONE_HOT[base] for base in sequence] for sequence in padded], dtype="float32")


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Return the scaled MRL prediction for each UTR."""
    name = input_dict["model_checkpoint"]
    _, length = CHECKPOINTS[name]
    model = _load(name)
    predictions = model.predict(encode(input_dict["sequences"], length), batch_size=128, verbose=0).reshape(-1)
    return {"scaled_mrl": [float(value) for value in predictions]}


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
