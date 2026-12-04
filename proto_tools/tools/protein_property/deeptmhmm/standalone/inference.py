"""Standalone DeepTMHMM 2 topology predictor."""

import contextlib
import json
import sys
from typing import Any

from standalone_helpers import get_logger, move_model_to_device, resolve_weights_dir

logger = get_logger(__name__)


class DeepTMHMM2Model:
    """Lazily loaded DeepTMHMM 2 ensemble with its ESM-2 650M backbone."""

    def __init__(self) -> None:
        """Defer loading until the first prediction."""
        self._loaded = False
        self.device: str | None = None
        self.model: Any = None

    def load(self, device: str) -> None:
        """Load the five topology and five membrane-type checkpoints, plus ESM-2, onto ``device``."""
        from deeptmhmm2_predictor import DeepTMHMM2  # type: ignore[import-not-found]

        logger.update_status("Loading DeepTMHMM 2 weights")
        # Upstream reports loading progress with print(); keep stdout clean for the worker protocol.
        with contextlib.redirect_stdout(sys.stderr):
            self.model = DeepTMHMM2(model_dir=resolve_weights_dir("deeptmhmm"), device=device)
        self.device = device
        self._loaded = True

    def to_device(self, device: str) -> None:
        """Move the ESM-2 backbone and every ensemble member to ``device``."""
        assert self.device is not None
        if device == self.device:
            return
        container = self.model._models
        container.topology_models = [move_model_to_device(m, self.device, device) for m in container.topology_models]
        container.memtype_models = [move_model_to_device(m, self.device, device) for m in container.memtype_models]
        container.device = device
        self.model._esm_model = move_model_to_device(self.model._esm_model, self.device, device)
        self.model._device = device
        self.device = device

    def predict(self, sequences: list[str], simplify_io: bool, device: str) -> list[dict[str, Any]]:
        """Run ``DeepTMHMM2.predict`` and return one plain record per sequence, in input order."""
        from deeptmhmm2_predictor.constants import MEMBRANE_TYPE_NAMES  # type: ignore[import-not-found]

        if not self._loaded:
            self.load(device)
        elif device != self.device:
            self.to_device(device)

        logger.update_status(f"Predicting topology for {len(sequences)} sequences")
        with contextlib.redirect_stdout(sys.stderr):
            predictions = self.model.predict(sequences, simplify_io=simplify_io, progress_bar=False)
        return [
            {
                "type": prediction.type,
                "membrane_types": list(prediction.membrane_types),
                "membrane_type_probabilities": {
                    name: round(float(prediction.membrane_types_probabilities[index]), 4)
                    for index, name in MEMBRANE_TYPE_NAMES.items()
                },
                "topology_string": prediction.topology_string,
                "segments": [[name, int(start), int(end)] for name, start, end in prediction.segments],
            }
            for prediction in predictions
        ]


_model: DeepTMHMM2Model | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Route a request to its operation."""
    global _model
    operation = input_dict.get("operation", "predict_topology")
    if operation != "predict_topology":
        raise ValueError(f"Unknown deeptmhmm operation: {operation}")
    if _model is None:
        _model = DeepTMHMM2Model()
    records = _model.predict(input_dict["sequences"], bool(input_dict["simplify_io"]), input_dict["device"])
    return {"predictions": records}


def to_device(device: str) -> dict[str, Any]:
    """Move the loaded model to ``device`` (called by DeviceManager)."""
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage (called by DeviceManager)."""
    from standalone_helpers import get_pytorch_memory_stats

    device = _model.device if _model is not None and _model.device else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("deeptmhmm: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as handle:
        input_data = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(input_data), handle)
