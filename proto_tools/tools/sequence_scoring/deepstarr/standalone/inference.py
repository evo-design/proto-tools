"""DeepSTARR and DeepSTARR-embryo Keras inference for the deepstarr toolkit env."""

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from standalone_helpers import StatusCounter, get_logger, require_weights_dir, serialize_output

logger = get_logger(__name__)

# Bundled checkpoints, relative to the weights dir; setup.sh downloads every one (Zenodo 5502060
# and 8011697). "deepstarr" is a Keras model prefix (<prefix>.json + <prefix>.h5); the embryo names
# are directories of Results_fold<NN>_<tissue>[_DeepSTARR2]_rep<N>/Model.{json,h5}.
_BUNDLED_CHECKPOINTS: dict[str, str] = {
    "deepstarr": "DeepSTARR.model",
    "enhancer_activity": "EnhancerActivity_model_files",
    "accessibility": "Accessibility_model_files",
}
_EMBRYO_MODEL_DIR = re.compile(r"^Results_fold(\d+)_(.+?)(?:_DeepSTARR2)?_rep(\d+)$")

# One-hot columns follow upstream's SequenceHelper.parse_alpha_to_seq: A, C, G, T; N is an all-zero row.
_BASE_INDEX = np.full(256, -1, dtype=np.int64)
for _i, _base in enumerate("ACGT"):
    _BASE_INDEX[ord(_base)] = _i
_ONE_HOT = np.vstack([np.eye(4, dtype=np.float32), np.zeros((1, 4), dtype=np.float32)])

_models: dict[str, Any] = {}  # Keras model per <prefix>, kept across persistent-worker calls
_finite_models: set[str] = set()  # prefixes whose weights are all finite


def one_hot(sequences: list[str]) -> np.ndarray:
    """One-hot encode equal-length ACGTN sequences as upstream does, shape ``(N, L, 4)``."""
    if len({len(seq) for seq in sequences}) != 1:
        raise ValueError("deepstarr: sequences in one call must share one length")
    codes = np.stack([np.frombuffer(seq.encode("ascii"), dtype=np.uint8) for seq in sequences])
    index = _BASE_INDEX[codes]
    index[index < 0] = 4  # N (validated upstream of the worker) -> zero row
    return _ONE_HOT[index]


def _load_model(prefix: str) -> Any:
    """Build a Keras model from ``<prefix>.json`` and load ``<prefix>.h5``, as upstream's load_model does."""
    if prefix in _models:
        return _models[prefix]
    from tensorflow.keras.models import model_from_json

    json_path, h5_path = Path(f"{prefix}.json"), Path(f"{prefix}.h5")
    for path in (json_path, h5_path):
        if not path.is_file():
            raise FileNotFoundError(f"deepstarr: model file does not exist: {path}")
    model = model_from_json(json_path.read_text())
    model.load_weights(str(h5_path))
    if all(np.isfinite(weight).all() for weight in model.get_weights()):
        _finite_models.add(prefix)
    else:
        logger.debug(f"deepstarr: {prefix} has NaN or inf weights")
    _models[prefix] = model
    return model


def _resolve(model_checkpoint: str) -> str:
    """Return the bundled checkpoint's path under the weights dir, or the user's own path as given."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        return str(Path(require_weights_dir("deepstarr")) / _BUNDLED_CHECKPOINTS[model_checkpoint])
    return str(Path(model_checkpoint).expanduser())


def _check_length(model: Any, sequences: list[str]) -> None:
    expected = model.input_shape[1]
    if expected is not None and len(sequences[0]) != expected:
        raise ValueError(f"deepstarr: model expects {expected} bp sequences, got {len(sequences[0])} bp")


def _predict(model: Any, x: np.ndarray, batch_size: int) -> list[np.ndarray]:
    """Run inference in batches; returns one ``(N,)`` array per model output."""
    chunks: list[list[np.ndarray]] = []
    for start in range(0, len(x), batch_size):
        out = model(x[start : start + batch_size], training=False)
        outs = out if isinstance(out, list | tuple) else [out]
        chunks.append([np.asarray(o, dtype=np.float64).reshape(-1) for o in outs])
    return [np.concatenate(parts) for parts in zip(*chunks, strict=True)]


def score_s2(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict developmental and housekeeping S2 enhancer activity (outputs 0 and 1, as upstream)."""
    sequences = input_dict["sequences"]
    logger.update_status("Loading DeepSTARR weights")
    model = _load_model(_resolve(input_dict["model_checkpoint"]))
    if len(model.outputs) != 2:
        raise ValueError(f"deepstarr: expected a model with 2 outputs (Dev, Hk), got {len(model.outputs)}")
    _check_length(model, sequences)
    logger.update_status(f"Scoring {len(sequences)} sequence{'s' * (len(sequences) != 1)}")
    dev, hk = _predict(model, one_hot(sequences), input_dict["batch_size"])
    return {"scores": [{"Dev": float(d), "Hk": float(h)} for d, h in zip(dev, hk, strict=True)]}


def embryo_models(root: str) -> dict[str, list[str]]:
    """Map each tissue to its sorted model prefixes in a Zenodo-layout model directory."""
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"deepstarr: model directory does not exist: {directory}")
    by_tissue: dict[str, list[str]] = {}
    for child in sorted(directory.iterdir()):
        match = _EMBRYO_MODEL_DIR.match(child.name)
        if match and (child / "Model.json").is_file():
            by_tissue.setdefault(match.group(2), []).append(str(child / "Model"))
    if not by_tissue:
        raise FileNotFoundError(f"deepstarr: no Results_fold*_<tissue>_rep*/Model.json models under {directory}")
    return by_tissue


def score_embryo(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Average each tissue's fold/replicate model predictions, as upstream's README recommends.

    Models whose published weights are non-finite are skipped; ``models_per_tissue`` counts the
    models that were averaged.
    """
    sequences = input_dict["sequences"]
    by_tissue = embryo_models(_resolve(input_dict["model_checkpoint"]))
    tissues = input_dict["tissues"] or list(by_tissue)
    missing = [tissue for tissue in tissues if tissue not in by_tissue]
    if missing:
        raise ValueError(f"deepstarr: no models for tissues {missing}; available: {sorted(by_tissue)}")

    x = one_hot(sequences)
    sums: dict[str, np.ndarray] = {}
    used: dict[str, int] = dict.fromkeys(tissues, 0)
    prefixes = [(tissue, prefix) for tissue in tissues for prefix in by_tissue[tissue]]
    logger.update_status("Loading DeepSTARR-embryo weights")
    for tissue, prefix in StatusCounter(logger, "Running model %d/%d", prefixes):
        model = _load_model(prefix)
        # Some published models (50 of the 327 on Zenodo 8011697) hold NaN weights, so they predict
        # NaN for every input under upstream's own scripts too; leave them out of the average.
        if prefix not in _finite_models:
            continue
        _check_length(model, sequences)
        (prediction,) = _predict(model, x, input_dict["batch_size"])
        sums[tissue] = sums.get(tissue, 0.0) + prediction
        used[tissue] += 1
    empty = [tissue for tissue in tissues if not used[tissue]]
    if empty:
        raise ValueError(f"deepstarr: every model for tissues {empty} has non-finite weights")
    skipped = len(prefixes) - sum(used.values())
    if skipped:
        logger.warning(f"deepstarr: left out {skipped} of {len(prefixes)} published models with NaN weights")
    means = {tissue: sums[tissue] / used[tissue] for tissue in tissues}
    return {
        "tissues": tissues,
        "models_per_tissue": used,
        "scores": [{tissue: float(means[tissue][i]) for tissue in tissues} for i in range(len(sequences))],
    }


_OPERATIONS = {"score_s2": score_s2, "score_embryo": score_embryo}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    handler = _OPERATIONS.get(operation)
    if handler is None:
        raise ValueError(f"deepstarr: unknown operation {operation!r}; valid: {sorted(_OPERATIONS)}")
    return handler(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """Confirm CPU placement; the models run on CPU only."""
    del device
    return {"success": True, "device": "cpu"}


def get_memory_stats() -> dict[str, Any]:
    """Report that GPU memory accounting is inapplicable."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("deepstarr: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
