"""Standalone metapredict disorder runner."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger

logger = get_logger(__name__)


def predict_disorder(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict per-residue disorder and domain boundaries for a batch of sequences."""
    import metapredict  # type: ignore[import-not-found]

    sequences = input_dict["sequences"]
    logger.update_status(f"Predicting disorder for {len(sequences)} sequences")
    objects = metapredict.predict_disorder(
        sequences,
        version=input_dict["version"],
        device="cpu",
        return_numpy=False,
        return_domains=True,
        disorder_threshold=input_dict["disorder_threshold"],
        minimum_IDR_size=input_dict["minimum_idr_size"],
        minimum_folded_domain=input_dict["minimum_folded_domain"],
        gap_closure=input_dict["gap_closure"],
        show_progress_bar=False,
        silence_warnings=True,
    )
    return {
        "predictions": [
            {
                "disorder": [float(score) for score in obj.disorder],
                "disordered_domain_boundaries": [
                    [int(start), int(end)] for start, end in obj.disordered_domain_boundaries
                ],
                "folded_domain_boundaries": [[int(start), int(end)] for start, end in obj.folded_domain_boundaries],
            }
            for obj in objects
        ]
    }


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Route a request to its operation."""
    operation = input_dict.get("operation", "predict_disorder")
    if operation != "predict_disorder":
        raise ValueError(f"Unknown metapredict operation: {operation}")
    return predict_disorder(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """Report CPU placement; the runner holds no persistent model state."""
    return {"success": True, "device": device, "note": "CPU tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that GPU memory accounting does not apply."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        input_data = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(input_data), handle)
