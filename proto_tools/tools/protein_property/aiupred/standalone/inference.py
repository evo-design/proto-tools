"""AIUPred standalone inference: per-residue disorder, binding, linker and redox profiles.

Mirrors the upstream ``aiupred`` CLI (``aiupred/cli.py``): disorder always, binding with ``-b``,
linker with ``-l`` and the redox profiles with ``-r``. The network weights ship inside the
pinned ``aiupred`` package, so nothing is downloaded at runtime.
"""

import json
import sys
from typing import Any

from standalone_helpers import (
    StatusCounter,
    get_logger,
    get_pytorch_memory_stats,
    move_model_to_device,
    serialize_output,
)

logger = get_logger(__name__)

# The three networks AIUPred loads; all of them move together between devices.
_MODULE_ATTRS = ("embedding_model", "disorder_decoder", "binding_decoder")


class AIUPredModel:
    """Lazy-loaded AIUPred predictor with device tracking."""

    def __init__(self) -> None:
        """Initialize an empty predictor slot."""
        self.predictor: Any = None
        self.device: str = "cpu"
        self._loaded = False

    def load(self, device: str) -> None:
        """Load the AIUPred networks onto ``device``."""
        if self._loaded:
            if device != self.device:
                self.to_device(device)
            return
        logger.update_status("Loading AIUPred networks")
        from aiupred import AIUPred  # type: ignore[import-not-found]

        # Build on CPU, then move: upstream's own device logic picks ``cuda:<gpu_num>`` itself and
        # warns when no GPU is present, while the worker has already been given its device.
        self.predictor = AIUPred(force_cpu=True)
        self._loaded = True
        self.to_device(device)

    def to_device(self, device: str) -> None:
        """Move every AIUPred network, and the tokenizer's target device, to ``device``."""
        import torch

        if self.predictor is not None:
            for attr in _MODULE_ATTRS:
                module = getattr(self.predictor, attr)
                setattr(self.predictor, attr, move_model_to_device(module, self.device, device))
            # ``_tokenize`` builds its tensor on ``predictor.device``.
            self.predictor.device = torch.device(device)
        self.device = device

    def predict(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Score each sequence the way the upstream CLI does."""
        self.load(input_dict.get("device", "cuda"))
        predictor = self.predictor
        predict_binding = bool(input_dict.get("predict_binding", False))
        predict_linker = bool(input_dict.get("predict_linker", False))
        redox = bool(input_dict.get("redox", False))
        sequences: list[str] = input_dict["sequences"]

        records = []
        for sequence in StatusCounter(logger, "Scoring sequence %d/%d", sequences):
            record: dict[str, Any] = {}
            if redox:
                redox_plus, redox_minus = predictor.predict_redox_profiles(sequence)
                bounds = predictor.get_redox_regions(redox_plus, redox_minus)
                record["disorder"] = redox_minus
                record["redox_plus_disorder"] = redox_plus
                # Upstream returns 0-based inclusive bounds; report 1-based inclusive spans.
                record["redox_regions"] = [[start + 1, end + 1] for start, end in sorted(bounds.items())]
                # Upstream feeds the Cys-to-Ser profile to the linker predictor in redox mode.
                linker_disorder = redox_plus
            else:
                record["disorder"] = predictor.predict_disorder(sequence)
                linker_disorder = record["disorder"]
            binding = predictor.predict_binding(sequence) if predict_binding else None
            if binding is not None:
                record["binding"] = binding
            if predict_linker:
                record["linker"] = predictor.predict_linker(
                    sequence, disorder_pred=linker_disorder, binding_pred=binding
                )
            records.append({key: _as_floats(value) for key, value in record.items()})
        return {"predictions": records}


def _as_floats(value: Any) -> Any:
    """Convert a numpy profile to a list of Python floats; pass other values through."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return [float(x) for x in np.atleast_1d(value)]
    return value


_model: AIUPredModel | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    if _model is None:
        _model = AIUPredModel()
    operation = input_dict["operation"]
    if operation == "predict":
        return serialize_output(_model.predict(input_dict))  # type: ignore[no-any-return]
    raise ValueError(f"aiupred: unknown operation {operation!r}; valid: ['predict']")


# ---------------------------------------------------------------------------
# Device management protocol (required by DeviceManager)
# ---------------------------------------------------------------------------
def to_device(device: str) -> dict[str, Any]:
    """Move the loaded networks to ``device`` (called by DeviceManager)."""
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage (called by DeviceManager)."""
    device = _model.device if _model is not None else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("aiupred: usage: python inference.py <input.json> <output.json>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
