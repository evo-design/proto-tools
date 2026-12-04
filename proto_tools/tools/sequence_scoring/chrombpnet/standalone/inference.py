"""ChromBPNet toolkit standalone inference: fold-ensembled ENCODE ChromBPNet and BPNet .h5 models."""

import base64
import hashlib
import json
import logging
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from standalone_helpers import StatusCounter, get_logger, serialize_output

logger = get_logger(__name__)

CONTEXT = 2114
OUTPUT = 1000
HF_BASE = "https://huggingface.co"
# Five folds of one ChromBPNet variant are about 130 MB of weights; keep a few models' worth loaded.
MAX_CACHED_CHECKPOINTS = 30

_BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def one_hot(sequences: list[str]) -> np.ndarray:
    """Encode 2,114 bp windows as ``(B, L, 4)`` float32 in A,C,G,T order; N and other bases are zeros."""
    encoded = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8).reshape(len(sequences), -1)
    one_hot_array: np.ndarray = (encoded[:, :, None] == _BASES[None, None, :]).astype(np.float32)
    return one_hot_array


def profile_probabilities(logits: np.ndarray) -> np.ndarray:
    """Softmax ``(B, 1000[, C])`` profile logits jointly over positions and channels.

    A ChromBPNet profile has one channel. A BPNet profile has a plus and a minus strand that
    share one distribution (the model card's "strands NOT independent").
    """
    flat = logits.astype(np.float64).reshape(logits.shape[0], -1)
    flat = np.exp(flat - flat.max(axis=1, keepdims=True))
    flat /= flat.sum(axis=1, keepdims=True)
    probabilities: np.ndarray = flat.reshape(logits.shape)
    return probabilities


def _logsumexp_last_axis(x: Any) -> Any:
    """``tf.math.reduce_logsumexp(x, axis=-1, keepdims=True)``, BPNet's count-control Lambda."""
    import tensorflow as tf

    return tf.math.reduce_logsumexp(x, axis=-1, keepdims=True)


def _name_logsumexp_lambdas(config: dict[str, Any]) -> bool:
    """Swap a marshalled logsumexp Lambda for ``_logsumexp_last_axis``; return whether any changed.

    ENCODE BPNet (bpnet-refactor ``bpnet/model/arch.py``) and the with-bias ChromBPNet
    (``chrombpnet_with_bias_model.py``) store ``lambda x: tf.math.reduce_logsumexp(x, axis=-1,
    keepdims=True)`` as Python 3.7/3.8 bytecode, which Python 3.11 cannot unmarshal. Any other
    Lambda is left alone, so an unknown one still fails loudly.
    """
    changed = False
    for layer in config["config"]["layers"]:
        if layer["class_name"] != "Lambda" or layer["config"].get("function_type") != "lambda":
            continue
        code = base64.b64decode(layer["config"]["function"][0])
        if b"reduce_logsumexp" in code and b"keepdims" in code:
            layer["config"]["function"] = "chrombpnet_logsumexp_last_axis"
            layer["config"]["function_type"] = "function"
            changed = True
    return changed


def _load_h5(path: str) -> Any:
    """Load an ENCODE ChromBPNet or BPNet Keras 2 ``.h5`` model for inference."""
    import h5py
    import tensorflow as tf

    custom_objects = {
        "tf": tf,
        "kb": tf.keras.backend,
        # BPNet saves its training subclass (bpnet.model.custommodel.CustomModel); its functional
        # graph is all inference needs, so it loads as a plain keras Model.
        "CustomModel": tf.keras.Model,
        "chrombpnet_logsumexp_last_axis": _logsumexp_last_axis,
    }
    with h5py.File(path, "r") as handle:
        config = json.loads(handle.attrs["model_config"])
    if not _name_logsumexp_lambdas(config):
        return tf.keras.models.load_model(path, compile=False, custom_objects=custom_objects)
    model = tf.keras.models.model_from_json(json.dumps(config), custom_objects=custom_objects)
    model.load_weights(path)
    return model


def _output_indices(model: Any) -> tuple[int, int]:
    """Return the indices of the profile-logit and log-count outputs."""
    names = list(model.output_names)
    profile = [i for i, name in enumerate(names) if "profile" in name]
    counts = [i for i, name in enumerate(names) if "count" in name]
    if len(profile) != 1 or len(counts) != 1:
        raise ValueError(f"chrombpnet: expected one profile and one log-count output, got {names}")
    return profile[0], counts[0]


def forward(model: Any, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run one checkpoint on a batch and return ``(probabilities (B, 1000, C), log_counts (B,))``.

    A model with control (bias) inputs, as ENCODE BPNet has, receives all-zero controls, which
    its model card allows for sequence-only predictions.
    """
    shapes = [tuple(t.shape) for t in model.inputs]
    if shapes[0][1:] != (CONTEXT, 4):
        raise ValueError(f"chrombpnet: model reads {shapes[0][1:]}, not ({CONTEXT}, 4) one-hot DNA")
    inputs: Any = x
    if len(shapes) > 1:
        inputs = [x, *[np.zeros((x.shape[0], *shape[1:]), dtype=np.float32) for shape in shapes[1:]]]
    outputs = model(inputs, training=False)
    profile_index, counts_index = _output_indices(model)
    logits = np.asarray(outputs[profile_index])
    log_counts = np.asarray(outputs[counts_index]).astype(np.float64)
    if logits.shape[1] != OUTPUT or log_counts.shape != (x.shape[0], 1):
        raise ValueError(f"chrombpnet: unexpected output shapes {logits.shape}, {log_counts.shape}")
    probs = profile_probabilities(logits)
    if probs.ndim == 2:
        probs = probs[:, :, None]
    return probs, log_counts[:, 0]


def aggregate(models: list[Any], x: np.ndarray, cores: list[tuple[int, int]]) -> dict[str, np.ndarray]:
    """Average the folds of one model.

    ``log_counts`` and the profile are averaged directly. ``counts`` and ``core_counts`` average
    each fold's expm1(log counts), the second weighted by the fold's profile mass inside the
    sequence core, as ``score_chrombpnet.py`` does.
    """
    fold_log_counts, counts, core_counts, profiles = [], [], [], []
    for model in models:
        probs, log_counts = forward(model, x)
        totals = np.expm1(log_counts)
        mass = np.array([probs[i, start:end, :].sum() for i, (start, end) in enumerate(cores)])
        fold_log_counts.append(log_counts)
        counts.append(totals)
        core_counts.append(totals * mass)
        profiles.append(probs)
    stacked = np.stack(fold_log_counts)
    return {
        "log_counts": stacked.mean(axis=0),
        "fold_log_counts": stacked.T,
        "counts": np.mean(counts, axis=0),
        "core_counts": np.mean(core_counts, axis=0),
        "profile": np.mean(profiles, axis=0),
    }


class ChromBPNetWorker:
    """Loads fold checkpoints on demand, keeps them across calls, and scores sequences."""

    def __init__(self) -> None:
        """Start with no checkpoints loaded."""
        self._checkpoints: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._configured = False

    def _configure(self) -> None:
        """Let TensorFlow grow GPU memory instead of claiming the whole device."""
        if self._configured:
            return
        import tensorflow as tf

        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
        self._configured = True

    @staticmethod
    def _resolve(spec: dict[str, Any]) -> str:
        """Return the local file of a spec, downloading a catalog checkpoint at its pinned revision."""
        if spec.get("path"):
            return str(spec["path"])
        from standalone_helpers import download_weights, require_weights_dir

        repo_id, revision, filename = spec["repo_id"], spec["revision"], spec["filename"]
        # The cache mirrors the repositories (<repo>/fold_N/...), so a local mirror of them can
        # serve as PROTO_CHROMBPNET_WEIGHTS_DIR.
        dest = Path(require_weights_dir("chrombpnet")) / repo_id.split("/", 1)[1] / filename
        url = f"{HF_BASE}/{repo_id}/resolve/{revision}/{filename}"
        return str(download_weights(url, dest))

    def checkpoints(self, specs: list[dict[str, Any]]) -> tuple[list[Any], list[dict[str, Any]]]:
        """Load (or reuse) every requested fold and report the file and SHA-256 each came from."""
        self._configure()
        models, applied = [], []
        counter = StatusCounter(logger, "Loading checkpoint %d/%d", total=len(specs))
        for index, spec in enumerate(specs, start=1):
            path = self._resolve(spec)
            stat = Path(path).stat()
            key = f"{path}:{stat.st_mtime_ns}:{stat.st_size}"
            if key in self._checkpoints:
                self._checkpoints.move_to_end(key)
            else:
                counter(index)
                self._checkpoints[key] = {"model": _load_h5(path), "file": path, "sha256": _sha256(path)}
                while len(self._checkpoints) > MAX_CACHED_CHECKPOINTS:
                    self._checkpoints.popitem(last=False)
            entry = self._checkpoints[key]
            models.append(entry["model"])
            applied.append({"fold": spec["fold"], "file": entry["file"], "sha256": entry["sha256"]})
        return models, applied

    def score(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Return fold-averaged counts (and optionally profiles) for each sequence."""
        models, applied = self.checkpoints(input_dict["checkpoints"])
        sequences, cores = input_dict["sequences"], [tuple(core) for core in input_dict["cores"]]
        batch_size, return_profile = int(input_dict["batch_size"]), bool(input_dict["return_profile"])
        rows: list[dict[str, Any]] = []
        logger.update_status(
            f"Scoring {len(sequences)} sequence{'s' if len(sequences) != 1 else ''}", level=logging.DEBUG
        )
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            result = aggregate(models, one_hot(batch), cores[start : start + batch_size])
            for i in range(len(batch)):
                row = {
                    "log_counts": float(result["log_counts"][i]),
                    "fold_log_counts": [float(v) for v in result["fold_log_counts"][i]],
                    "counts": float(result["counts"][i]),
                    "core_counts": float(result["core_counts"][i]),
                }
                if return_profile:
                    # (C, 1000): one row per channel (ChromBPNet 1, BPNet plus and minus strand).
                    row["profile"] = result["profile"][i].T.tolist()
                rows.append(row)
        if not all(np.isfinite(row["log_counts"]) for row in rows):
            raise ValueError("chrombpnet: nonfinite predictions")
        return {"scores": rows, "applied": applied}


_worker = ChromBPNetWorker()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Route a request to the worker operation it names."""
    operation = input_dict["operation"]
    if operation in ("accessibility", "bpnet"):
        return _worker.score(input_dict)
    raise ValueError(f"chrombpnet: unknown operation {operation!r}; valid: ['accessibility', 'bpnet']")


def get_memory_stats() -> dict[str, Any]:
    """Report memory usage (called by DeviceManager). TF stats are not tracked."""
    return {"available": False, "framework": "tensorflow", "reason": "TensorFlow memory stats not tracked"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("chrombpnet: usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
