"""Standalone APARENT2 runner: a NumPy forward pass of the published Keras ResNet on 205-nt windows."""

import json
import os
import sys
from typing import Any

import numpy as np
from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)

# Bundled checkpoint names -> file under the weights dir. setup.sh downloads each file.
CHECKPOINTS = {"aparent2": "aparent_all_libs_resnet_no_clinvar_wt_ep_5.h5"}
# Upstream library order (aparent/data/aparent_data_plasmid_v2.py, unique_libraries); index 11 is 'array'.
LIBRARIES = [
    "tomm5_up_n20c20_dn_c20",
    "tomm5_up_c20n20_dn_c20",
    "tomm5_up_n20c20_dn_n20",
    "tomm5_up_c20n20_dn_n20",
    "doubledope",
    "simple",
    "atr",
    "hsp",
    "snh",
    "sox",
    "wha",
    "array",
    "aar",
]
WINDOW = 205
# Architecture of load_aparent_model (aparent/model/aparent_model_plasmid_resnet.py): 7 groups of 4 residual blocks.
DILATIONS = [1, 2, 4, 8, 4, 2, 1]
BLOCKS_PER_GROUP = 4
BN_EPSILON = 1e-3
_ONE_HOT = {"A": 0, "C": 1, "G": 2, "T": 3}
_weights: dict[str, dict[str, Any]] = {}


def _load(name: str) -> dict[str, Any]:
    """Read every layer's weights from the Keras .h5 file into NumPy arrays keyed by layer name."""
    if name not in _weights:
        import h5py

        logger.update_status("Loading APARENT2 weights")
        path = os.path.join(require_weights_dir("aparent2"), CHECKPOINTS[name])
        layers: dict[str, Any] = {}
        with h5py.File(path, "r") as handle:
            group = handle["model_weights"]
            for layer in group:
                values = {
                    key.split("/")[-1].split(":")[0]: np.asarray(group[layer][key]) for key in _datasets(group[layer])
                }
                if values:
                    layers[layer] = values
        _weights[name] = layers
    return _weights[name]


def _datasets(group: Any) -> list[str]:
    names: list[str] = []
    group.visit(lambda key: names.append(key) if hasattr(group[key], "shape") else None)
    return names


def encode(windows: list[str]) -> Any:
    """One-hot encode 205-nt windows as (batch, 205, 4); N is an all-zero row, as upstream encodes padding."""
    batch = np.zeros((len(windows), WINDOW, 4), dtype=np.float32)
    for row, window in enumerate(windows):
        if len(window) != WINDOW:
            raise ValueError(f"window {row} is {len(window)} nt; APARENT2 reads exactly {WINDOW}")
        for position, base in enumerate(window):
            if base in _ONE_HOT:
                batch[row, position, _ONE_HOT[base]] = 1.0
    return batch


def _conv(x: Any, layer: dict[str, Any], dilation: int = 1) -> Any:
    """Keras Conv2D with a (1, k) kernel and 'same' zero padding, on (batch, length, channels)."""
    kernel, bias = layer["kernel"][0], layer["bias"]  # kernel: (k, in, out)
    width = kernel.shape[0]
    pad = (width - 1) // 2 * dilation
    padded = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    length = x.shape[1]
    out = np.zeros((x.shape[0], length, kernel.shape[2]), dtype=np.float32)
    for tap in range(width):
        out += padded[:, tap * dilation : tap * dilation + length, :] @ kernel[tap]
    return out + bias


def _batch_norm(x: Any, layer: dict[str, Any]) -> Any:
    """Keras BatchNormalization in inference mode (moving statistics)."""
    scale = layer["gamma"] / np.sqrt(layer["moving_variance"] + BN_EPSILON)
    return (x - layer["moving_mean"]) * scale + layer["beta"]


def forward(weights: dict[str, Any], onehot: Any, library: str) -> Any:
    """Return cleavage probabilities (batch, 206): 205 window positions, then the distal (no-cleavage) slot."""
    x = _conv(onehot, weights["aparent_conv_0"])
    skips = []
    for group, dilation in enumerate(DILATIONS):
        skips.append(_conv(x, weights[f"aparent_skip_conv_{group}"]))
        for block in range(BLOCKS_PER_GROUP):
            prefix = f"aparent_resblock_{group}_{block}"
            h = np.maximum(_batch_norm(x, weights[f"{prefix}_batch_norm_0"]), 0.0)
            h = _conv(h, weights[f"{prefix}_conv_0"], dilation)
            h = np.maximum(_batch_norm(h, weights[f"{prefix}_batch_norm_1"]), 0.0)
            x = _conv(h, weights[f"{prefix}_conv_1"], dilation) + x
    hidden = _conv(x, weights["aparent_last_block_conv"]) + sum(skips)
    logits = _conv(hidden, weights["aparent_final_conv"])[:, :, 0]
    logits = np.concatenate([logits, np.zeros((logits.shape[0], 1), dtype=logits.dtype)], axis=1)
    lib_conv = weights["aparent_lib_conv"]
    lib_index = LIBRARIES.index(library)
    logits = logits + lib_conv["kernel"][:, lib_index, 0] + lib_conv["bias"][0, :, 0]
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits.astype(np.float64))
    return probs / probs.sum(axis=1, keepdims=True)


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Return the 206 cleavage probabilities of each sequence's 205-nt window."""
    weights = _load(input_dict["model_checkpoint"])
    onehot = encode(input_dict["windows"])
    rows = [
        forward(weights, onehot[start : start + 512], input_dict["library"]) for start in range(0, len(onehot), 512)
    ]
    probs = np.concatenate(rows, axis=0) if rows else np.zeros((0, WINDOW + 1))
    return {"cleavage_probs": probs.tolist()}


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
