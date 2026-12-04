"""Standalone TIGER runner: score every on-target Cas13d guide with the user-staged upstream tiger.py.

TIGER is not redistributed. The user stages upstream's tiger.py, model/ and parameter
pickles in the weights directory (see SETUP.md), and this runner imports that tiger.py and
calls its own functions, following its get_on_target_predictions and tiger_exhibit.
"""

import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)

_state: dict[str, Any] = {}


def _load() -> dict[str, Any]:
    if not _state:
        import pandas as pd

        weights_dir = require_weights_dir("tiger")
        logger.update_status("Loading TIGER")
        sys.path.insert(0, weights_dir)
        import tiger  # type: ignore[import-not-found]  # the user-staged upstream module

        _state["tiger"] = tiger
        _state["model"] = tiger.tf.keras.models.load_model(os.path.join(weights_dir, "model"))
        _state["calibration"] = pd.read_pickle(os.path.join(weights_dir, "calibration_params.pkl"))
        _state["scoring"] = pd.read_pickle(os.path.join(weights_dir, "scoring_params.pkl"))
    return _state


def on_target(sequence: str) -> list[dict[str, Any]]:
    """Return every guide tiling one transcript, as upstream's 'all' mode reports it."""
    import numpy as np

    state = _load()
    tiger = state["tiger"]
    target_seq, guide_seq, model_inputs = tiger.process_data(sequence)
    lfc = state["model"].predict(model_inputs, batch_size=tiger.BATCH_SIZE_COMPUTE, verbose=False)[:, 0]
    lfc = tiger.calibrate_predictions(lfc, num_mismatches=np.zeros_like(lfc), params=state["calibration"])
    scores = tiger.score_predictions(lfc, params=state["scoring"])
    context_5p, context_3p = tiger.CONTEXT_5P, tiger.CONTEXT_3P
    return [
        {
            "position": index + context_5p + 1,
            "target_site": target[context_5p : len(target) - context_3p],
            "guide": guide[::-1],
            "lfc_estimate": float(estimate),
            "guide_score": float(score),
        }
        for index, (target, guide, estimate, score) in enumerate(zip(target_seq, guide_seq, lfc, scores, strict=True))
    ]


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Score all on-target guides for each transcript."""
    if input_dict.get("operation") != "on_target":
        raise ValueError(f"Unknown TIGER operation: {input_dict.get('operation')!r}")
    return {"results": [on_target(sequence) for sequence in input_dict["sequences"]]}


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
