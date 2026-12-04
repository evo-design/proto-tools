"""SAPIENs (uASPIre RBS ResNet ensemble) standalone runner for ToolInstance venv execution.

The ten published Keras 2.2.4 models are rebuilt in tf.keras from their published
hyperparameters and their weights are read from the .h5 files in layer order. The
upstream files cannot be loaded with ``load_model`` on current Python, because their
Lambda layers hold marshalled Python 3.6 bytecode.

Usage (called by ToolInstance, not directly):
    python inference.py <input.json> <output.json>
"""

import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, resolve_weights_dir

logger = get_logger(__name__)

SEQUENCE_LENGTH = 17
# seq2onehot channel order in SAPIENs code/training/utils.py.
_ALPHABET = "ATCG"
_SEEDS = (10, 20, 30, 40, 50)
_EPOCH = 52
# code/training/utils_model.py: hyperparameters selected on the validation set.
_HYPERPARAMETERS = {
    1: {"filters": 64, "kernel": 9},
    2: {"filters": 512, "kernel": 10},
}
_N_MODULES = 3
_N_UNITS_MLP = 64
_EPS = 1e-9


def weight_files() -> list[tuple[int, int, str]]:
    """(model number, seed, file name) for the ten ensemble members."""
    return [(m, s, f"model{m}_ens{s}_eval{_EPOCH}.h5") for m in (1, 2) for s in _SEEDS]


# =============================================================================
# Model
# =============================================================================
def _build_member(model_number: int) -> Any:
    """Rebuild one SAPIENs ResNet (resnet_model.UncerEstim.core_model) for 17 x 4 input."""
    import tensorflow as tf
    from tensorflow.keras import layers

    hp = _HYPERPARAMETERS[model_number]
    inputs = layers.Input(shape=(SEQUENCE_LENGTH, 4))
    x = inputs
    for _ in range(_N_MODULES):
        shortcut = x
        y = layers.Conv1D(hp["filters"], hp["kernel"], padding="same")(x)
        y = layers.BatchNormalization()(y)
        y = layers.LeakyReLU()(y)
        y = layers.Conv1D(hp["filters"], 1, padding="same")(y)
        y = layers.BatchNormalization()(y)
        if shortcut.shape[2] != hp["filters"]:
            shortcut = layers.Conv1D(hp["filters"], 1, padding="same")(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)
        x = layers.LeakyReLU()(layers.add([shortcut, y]))
    x = layers.Flatten()(x)
    heads = []
    for _ in range(2):  # alpha, beta
        h = layers.Dense(_N_UNITS_MLP)(x)
        h = layers.BatchNormalization()(h)
        heads.append(layers.LeakyReLU()(h))
    alpha = layers.Dense(1, activation="softplus")(heads[0]) + _EPS
    beta = layers.Dense(1, activation="softplus")(heads[1]) + _EPS
    return tf.keras.Model(inputs, tf.concat([alpha, beta], axis=1))


def _load_member_weights(model: Any, path: str) -> None:
    """Copy weights from an upstream full-model .h5 into the rebuilt model, layer by layer in order."""
    import h5py  # type: ignore[import-not-found]

    with h5py.File(path, "r") as f:
        group = f.get("model_weights", f)
        stored = []
        for name in group.attrs["layer_names"]:
            layer_group = group[name.decode() if isinstance(name, bytes) else name]
            names = [n.decode() if isinstance(n, bytes) else n for n in layer_group.attrs["weight_names"]]
            if names:
                stored.append([layer_group[n][()] for n in names])
    targets = [layer for layer in model.layers if layer.weights]
    if len(stored) != len(targets):
        raise ValueError(f"sapiens_rbs: {path} has {len(stored)} weighted layers, rebuilt model has {len(targets)}")
    for layer, values in zip(targets, stored, strict=True):
        if [w.shape for w in layer.get_weights()] != [v.shape for v in values]:
            raise ValueError(f"sapiens_rbs: weight shape mismatch at layer {layer.name} in {path}")
        layer.set_weights(values)


class SapiensEnsemble:
    """The ten-member SAPIENs ensemble with lazy loading."""

    def __init__(self) -> None:
        """Create an empty ensemble; weights load on first prediction."""
        self._loaded = False
        self.members: list[Any] = []

    def load(self) -> None:
        """Rebuild every member and load its weights from the model cache."""
        weights_dir = resolve_weights_dir("sapiens_rbs")
        logger.update_status("Loading SAPIENs ensemble weights")
        for model_number, _seed, name in weight_files():
            member = _build_member(model_number)
            _load_member_weights(member, os.path.join(weights_dir, name))
            self.members.append(member)
        self._loaded = True

    def predict(self, sequences: list[str], batch_size: int) -> tuple[list[float], list[float]]:
        """Ensemble mean and standard deviation of the Beta predictive distribution (BetaLayer)."""
        import numpy as np

        if not self._loaded:
            self.load()
        index = {c: i for i, c in enumerate(_ALPHABET)}
        onehot = np.zeros((len(sequences), SEQUENCE_LENGTH, 4), dtype="float32")
        for i, seq in enumerate(sequences):
            for j, c in enumerate(seq):
                onehot[i, j, index[c]] = 1.0
        mus, sigma2s = [], []
        for member in self.members:
            out = member.predict(onehot, batch_size=batch_size, verbose=0).astype("float64")
            a, b = out[:, 0], out[:, 1]
            mus.append(a / (a + b))
            sigma2s.append(a * b / ((a + b) ** 2 * (a + b + 1)))
        mu = np.stack(mus)
        mean = mu.mean(axis=0)
        variance = np.stack(sigma2s).mean(axis=0) + mu.var(axis=0)
        return mean.tolist(), np.sqrt(variance).tolist()


_model: SapiensEnsemble | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict RBS strength for each 17 nt sequence."""
    global _model
    if _model is None:
        _model = SapiensEnsemble()
    sequences = input_dict["sequences"]
    logger.update_status(f"Scoring {len(sequences)} RBS sequences")
    mean, std = _model.predict(sequences, int(input_dict["batch_size"]))
    return {"strength": mean, "uncertainty": std}


# =============================================================================
# Device protocol
# =============================================================================
def to_device(device: str) -> dict[str, Any]:
    """TensorFlow places the small models itself; nothing to move."""
    return {"success": True, "device": device, "note": "TensorFlow manages placement"}


def get_memory_stats() -> dict[str, Any]:
    """The ensemble runs on CPU."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


# =============================================================================
# Entry point (called by ToolInstance)
# =============================================================================
if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    output = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(output, f)
