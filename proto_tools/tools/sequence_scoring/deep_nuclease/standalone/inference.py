"""DeepSpCas9 and Seq-deepCpf1 inference: numpy forward passes over the published weights.

DeepSpCas9 (Kim et al. 2019) is restored from the TensorFlow checkpoint that genet
loads; Seq-deepCpf1 (Kim et al. 2018) from the Keras 1 / Theano HDF5 file published
with DeepCpf1. Both networks are small CNNs, so inference runs on CPU in numpy and
reproduces the upstream implementations (dropout is inactive at inference).

Usage (called by ToolInstance, not directly):
    python inference.py <input.json> <output.json>
"""

import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)

SPCAS9_CHECKPOINT = "PreTrain-Final-3-5-7-100-70-40-0.001-550-80-60"
SEQ_DEEPCPF1_WEIGHTS = "Seq_deepCpf1_weights.h5"
_SPCAS9_FILTERS = ((3, 100), (5, 70), (7, 40))
_BASES = "ACGT"


def _one_hot(sequences: list[str], length: int) -> Any:
    import numpy as np

    x = np.zeros((len(sequences), length, 4), dtype=np.float32)
    for i, seq in enumerate(sequences):
        for j, base in enumerate(seq):
            x[i, j, _BASES.index(base)] = 1.0
    return x


def _conv1d_relu(x: Any, kernel: Any, bias: Any) -> Any:
    """Valid 1-D cross-correlation over (batch, length, 4) with a (width, 4, filters) kernel, then ReLU."""
    import numpy as np

    width = kernel.shape[0]
    windows = np.stack([x[:, k : x.shape[1] - width + 1 + k, :] for k in range(width)], axis=2)
    return np.maximum(np.einsum("blkc,kcf->blf", windows, kernel) + bias, 0.0)


def _avg_pool2(x: Any) -> Any:
    """Average-pool pairs of positions (window 2, stride 2) over an even-length axis 1."""
    batch, length, channels = x.shape
    return x.reshape(batch, length // 2, 2, channels).mean(axis=2)


class DeepSpCas9:
    """DeepSpCas9: three parallel conv branches, two dense layers, linear output."""

    def __init__(self, weights_dir: str) -> None:
        """Read the DeepSpCas9 variables from the TensorFlow checkpoint in ``weights_dir``."""
        import tensorflow as tf

        reader = tf.train.load_checkpoint(os.path.join(weights_dir, SPCAS9_CHECKPOINT))
        self.convs = [
            (reader.get_tensor(f"conv{i}_W")[0], reader.get_tensor(f"conv{i}_b")) for i in (1, 2, 3)
        ]  # kernels stored as (1, width, 4, filters)
        self.dense = [
            (reader.get_tensor("Fully_Connected_Layer1/W_fcl1"), reader.get_tensor("Fully_Connected_Layer1/B_fcl1")),
            (reader.get_tensor("Fully_Connected_Layer2/W_fcl2"), reader.get_tensor("Fully_Connected_Layer2/B_fcl2")),
        ]
        self.out = (reader.get_tensor("Output_Layer/W_out"), reader.get_tensor("Output_Layer/B_out"))

    def predict(self, sequences: list[str]) -> list[float]:
        """Return the predicted indel frequency for each 30-nt context."""
        import numpy as np

        x = _one_hot(sequences, 30)
        branches = [_avg_pool2(_conv1d_relu(x, w, b)).reshape(len(sequences), -1) for w, b in self.convs]
        h = np.concatenate(branches, axis=1)
        for w, b in self.dense:
            h = np.maximum(h @ w + b, 0.0)
        return [float(v) for v in (h @ self.out[0] + self.out[1])[:, 0]]


class SeqDeepCpf1:
    """Seq-deepCpf1: one conv layer, three dense layers, linear output (Theano-trained)."""

    def __init__(self, weights_dir: str) -> None:
        """Read the Seq-deepCpf1 layers from the Keras 1 HDF5 file in ``weights_dir``."""
        import h5py  # type: ignore[import-not-found]

        def layer(handle: Any, name: str) -> tuple[Any, Any]:
            return handle[name][f"{name}_W"][()], handle[name][f"{name}_b"][()]

        with h5py.File(os.path.join(weights_dir, SEQ_DEEPCPF1_WEIGHTS), "r") as h:
            kernel, bias = layer(h, "convolution1d_157")
            # Theano convolution flips the kernel; reverse the width axis for cross-correlation.
            self.conv = (kernel[::-1, 0], bias)
            self.dense = [layer(h, n) for n in ("dense_490", "dense_491", "dense_492")]
            self.out = layer(h, "dense_493")

    def predict(self, sequences: list[str]) -> list[float]:
        """Return the predicted indel frequency for each 34-nt context."""
        import numpy as np

        x = _one_hot(sequences, 34)
        h = _avg_pool2(_conv1d_relu(x, *self.conv)).reshape(len(sequences), -1)
        for w, b in self.dense:
            h = np.maximum(h @ w + b, 0.0)
        return [float(v) for v in (h @ self.out[0] + self.out[1])[:, 0]]


_MODELS: dict[str, Any] = {}
_MODEL_CLASSES = {"spcas9": DeepSpCas9, "ascpf1": SeqDeepCpf1}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Score the request's contexts with the requested model."""
    operation = input_dict["operation"]
    if operation not in _MODEL_CLASSES:
        raise ValueError(f"deep_nuclease: unknown operation {operation!r}")
    if operation not in _MODELS:
        logger.update_status("Loading model weights")
        _MODELS[operation] = _MODEL_CLASSES[operation](require_weights_dir("deep_nuclease"))
    sequences = input_dict["sequences"]
    logger.update_status(f"Scoring {len(sequences)} contexts")
    return {"scores": _MODELS[operation].predict(sequences)}


def to_device(device: str) -> dict[str, Any]:
    """CPU-only numpy inference, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CPU tool"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"deep_nuclease: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
