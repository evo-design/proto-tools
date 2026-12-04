"""Standalone DeepSilencer runner: rebuilds upstream's Keras network and loads its weights."""

import json
import os
import re
import sys
from typing import Any

import numpy as np
from standalone_helpers import get_logger, resolve_weights_dir

logger = get_logger(__name__)

SEQ_LENGTH = 200
KMER_K = 5

# Bundled names (host-side ``DEEPSILENCER_BUNDLED_MODELS``) -> files fetched by setup.sh.
_BUNDLED_CHECKPOINTS: dict[str, str] = {
    "kmer_seq": "kmer_seq.h5",
    "kmer_seq_self_projection": "kmer_seq_self_projection.h5",
}

# Upstream code/Loading_data.py: acgt2num (one-hot rows) and encoding_matrix (k-mer index digits).
_BASE_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}

# Layers with weights, in the order upstream's DeepSilencer.__init__ creates them. Keras numbers
# auto-named layers by creation, so sorting a weights file's conv2d_N / dense_N groups by N recovers
# this order whatever session-dependent offsets the file's names carry.
_CONV_LAYERS = ("seq_conv1", "seq_conv2", "seq_conv7")
_DENSE_LAYERS = ("dense_seq", "dense1", "dense_kmer", "dense3", "pred_output")

_model: Any = None
_model_path: str | None = None


def one_hot(sequences: list[str]) -> np.ndarray:
    """Encode sequences as upstream ``seq2mat`` does, reshaped to the model's ``(N, 4, L, 1)`` input."""
    mat = np.zeros((len(sequences), 4, SEQ_LENGTH, 1), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for pos, base in enumerate(seq):
            mat[row, _BASE_INDEX[base], pos, 0] = 1.0
    return mat


def kmer_spectrum(sequences: list[str], k: int = KMER_K) -> np.ndarray:
    """Count overlapping k-mers as upstream ``seq_to_kspec``; index is the base-4 number of the k-mer."""
    counts = np.zeros((len(sequences), 4**k), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for start in range(len(seq) - k + 1):
            index = 0
            for base in seq[start : start + k]:
                index = index * 4 + _BASE_INDEX[base]
            counts[row, index] += 1.0
    return counts


def build_model() -> Any:
    """Upstream ``DeepSilencer`` (code/DeepSilencer.py) in tf.keras, returning probability and logit."""
    from tensorflow import keras

    layers = keras.layers
    input_seq = keras.Input(shape=(4, SEQ_LENGTH, 1))
    input_kmer = keras.Input(shape=(4**KMER_K,))
    x = layers.Conv2D(64, (4, 10), activation="relu", padding="valid", name="seq_conv1")(input_seq)
    x = layers.Conv2D(32, (1, 3), activation="relu", padding="same", name="seq_conv2")(x)
    x = layers.MaxPooling2D(pool_size=(1, 4))(x)
    x = layers.Conv2D(8, (1, 3), activation="relu", padding="same", name="seq_conv7")(x)
    x = layers.MaxPooling2D(pool_size=(1, 2))(x)
    x = layers.Flatten()(x)
    dense_seq = layers.Dense(32, activation="relu", name="dense_seq")(x)
    k = layers.Dense(64, activation="relu", name="dense1")(input_kmer)
    dense_kmer = layers.Dense(8, activation="relu", name="dense_kmer")(k)
    merged = layers.Concatenate(axis=1)([dense_seq, dense_kmer])
    dense3 = layers.Dense(8, activation="relu", name="dense3")(merged)
    logit = layers.Dense(1, name="pred_output")(dense3)
    prob = layers.Activation("sigmoid")(logit)
    return keras.Model(inputs=[input_seq, input_kmer], outputs=[prob, logit])


def _numbered_groups(f: Any, prefix: str) -> list[str]:
    """Names of weight-bearing ``{prefix}_N`` groups in a Keras weights file, sorted by ``N``."""
    names = [n.decode() if isinstance(n, bytes) else n for n in f.attrs["layer_names"]]
    pattern = re.compile(rf"^{prefix}(?:_(\d+))?$")
    found = [(int(m.group(1) or 0), n) for n in names if (m := pattern.match(n)) and len(f[n].attrs["weight_names"])]
    return [n for _, n in sorted(found)]


def load_weights(model: Any, path: str) -> None:
    """Assign a Keras-2 ``save_weights`` HDF5 file to the rebuilt layers by creation order, checking shapes."""
    import h5py  # type: ignore[import-not-found]

    with h5py.File(path, "r") as f:
        if "layer_names" not in f.attrs:
            raise ValueError(f"{path} is not a Keras weights file (no layer_names attribute)")
        for prefix, targets in (("conv2d", _CONV_LAYERS), ("dense", _DENSE_LAYERS)):
            groups = _numbered_groups(f, prefix)
            if len(groups) != len(targets):
                raise ValueError(f"{path}: expected {len(targets)} {prefix} layers, found {groups}")
            for group, target in zip(groups, targets, strict=True):
                layer = model.get_layer(target)
                weight_names = [n.decode() if isinstance(n, bytes) else n for n in f[group].attrs["weight_names"]]
                values = [np.asarray(f[group][n]) for n in weight_names]
                expected = [tuple(w.shape) for w in layer.get_weights()]
                if [v.shape for v in values] != expected:
                    raise ValueError(
                        f"{path}: {group} shapes {[v.shape for v in values]} do not fit {target} {expected}"
                    )
                layer.set_weights(values)


def resolve_checkpoint(model_checkpoint: str) -> str:
    """Map a bundled name to its file in the weights cache; treat anything else as a user path."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        weights_dir = resolve_weights_dir("deepsilencer")
        if weights_dir is None:
            raise RuntimeError("deepsilencer: could not resolve the weights directory")
        path = os.path.join(weights_dir, _BUNDLED_CHECKPOINTS[model_checkpoint])
    else:
        path = os.path.expanduser(model_checkpoint)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"deepsilencer: checkpoint not found: {path}")
    return path


def _ensure_model(model_checkpoint: str) -> Any:
    """Build and load the model once per checkpoint."""
    global _model, _model_path
    path = resolve_checkpoint(model_checkpoint)
    if _model is None or _model_path != path:
        logger.update_status("Loading DeepSilencer weights")
        model = build_model()
        load_weights(model, path)
        _model, _model_path = model, path
    return _model


def score(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Return silencer probability and logit for each sequence."""
    sequences = input_dict["sequences"]
    bad = [len(s) for s in sequences if len(s) != SEQ_LENGTH or set(s) - set(_BASE_INDEX)]
    if bad:
        raise ValueError(f"deepsilencer: sequences must be {SEQ_LENGTH} bp of A/C/G/T; got a length-{bad[0]} input")
    model = _ensure_model(input_dict["model_checkpoint"])
    logger.update_status("Scoring sequences")
    prob, logit = model.predict(
        [one_hot(sequences), kmer_spectrum(sequences)], batch_size=int(input_dict["batch_size"]), verbose=0
    )
    return {"probabilities": prob.reshape(-1).tolist(), "logits": logit.reshape(-1).tolist()}


_OPERATIONS = {"score": score}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker and one-shot execution."""
    operation = input_dict.get("operation", "score")
    handler = _OPERATIONS.get(operation)
    if handler is None:
        raise ValueError(f"deepsilencer: unknown operation {operation!r}; valid: {sorted(_OPERATIONS)}")
    return handler(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """Confirm CPU placement; the model is small and runs on CPU only."""
    del device
    return {"success": True, "device": "cpu"}


def get_memory_stats() -> dict[str, Any]:
    """Report that GPU memory accounting does not apply."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        input_data = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(input_data), handle)
