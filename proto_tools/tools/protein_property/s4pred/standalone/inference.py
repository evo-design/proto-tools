"""S4PRED standalone inference for ToolInstance venv execution."""

import json
import os
import sys
from typing import Any

from standalone_helpers import (
    StatusCounter,
    get_logger,
    move_model_to_device,
    resolve_weights_dir,
    serialize_output,
)

logger = get_logger(__name__)

# setup.sh checks out the upstream repo (network.py, utilities.py) and extracts the five
# ensemble weight files under the toolkit's weights dir.
_REPO_DIRNAME = "s4pred_repo"
_WEIGHT_FILES = [f"weights_{index}.pt" for index in range(1, 6)]
_STATES = "CHE"  # upstream ind2char: 0 -> C, 1 -> H, 2 -> E


class S4PREDModel:
    """Lazily loaded S4PRED five-model ensemble."""

    def __init__(self) -> None:
        """Start unloaded; weights load on the first prediction."""
        self._loaded = False
        self.device: str | None = None
        self.model: Any = None
        self.aas2int: Any = None

    def load(self, device: str) -> None:
        """Build the upstream network and load the five ensemble members onto ``device``."""
        import torch

        logger.update_status("Loading S4PRED weights")
        weights_dir = resolve_weights_dir("s4pred")
        repo_dir = os.path.join(weights_dir, _REPO_DIRNAME)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from network import S4PRED  # type: ignore[import-not-found]
        from utilities import aas2int  # type: ignore[import-not-found]

        model = S4PRED()
        members = [model.model_1, model.model_2, model.model_3, model.model_4, model.model_5]
        for member, filename in zip(members, _WEIGHT_FILES, strict=True):
            path = os.path.join(weights_dir, "weights", filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"s4pred: weight file {path} is missing; rerun the s4pred env setup")
            member.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        model.requires_grad_(False)
        self.model = model.to(device)
        self.aas2int = aas2int
        self.device = device
        self._loaded = True

    def predict(self, sequences: list[str], device: str) -> dict[str, Any]:
        """Predict states and C/H/E probabilities for each sequence, one sequence per forward pass."""
        import torch

        if not self._loaded:
            self.load(device)
        elif self.device != device:
            self.to_device(device)

        predictions = []
        for sequence in StatusCounter(logger, "Predicting sequence %d/%d", sequences):
            with torch.no_grad():
                tokens = torch.tensor([self.aas2int(sequence)], device=self.device)
                # The upstream network squeezes its output, which drops the residue axis of a
                # one-residue sequence; restoring it leaves every longer sequence unchanged.
                log_probs = self.model(tokens).reshape(-1, 3)
                states = log_probs.argmax(-1)
                # As upstream run_model.py: leave log space, then renormalize each row.
                probs = log_probs.exp()
                probs = probs / probs.sum(-1, keepdim=True)
            predictions.append(
                {
                    "secondary_structure": "".join(_STATES[int(state)] for state in states.cpu().tolist()),
                    "probabilities": probs.cpu(),
                }
            )
        return {"predictions": predictions}

    def to_device(self, device: str) -> None:
        """Move the loaded ensemble to ``device``."""
        if not self._loaded:
            raise ValueError("s4pred: cannot move an unloaded model; call load() first")
        if self.device != device:
            self.model = move_model_to_device(self.model, self.device, device)
            self.device = device


_model: S4PREDModel | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    if _model is None:
        _model = S4PREDModel()

    operation = input_dict["operation"]
    if operation == "predict":
        return serialize_output(_model.predict(input_dict["sequences"], input_dict["device"]))  # type: ignore[no-any-return]
    raise ValueError(f"s4pred: unknown operation {operation!r}; valid: ['predict']")


# ---------------------------------------------------------------------------
# Device management protocol (required by DeviceManager)
# ---------------------------------------------------------------------------
def to_device(device: str) -> dict[str, Any]:
    """Move model to specified device (called by DeviceManager)."""
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage (called by DeviceManager)."""
    from standalone_helpers import get_pytorch_memory_stats

    device = _model.device if _model is not None and _model.device is not None else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("s4pred: usage: python inference.py <input.json> <output.json>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
