"""Standalone RibonanzaNet inference: per-nucleotide 2A3 and DMS reactivity."""

import contextlib
import json
import os
import sys
from types import SimpleNamespace
from typing import Any

from standalone_helpers import (
    StatusCounter,
    get_logger,
    get_pytorch_memory_stats,
    move_model_to_device,
    require_weights_dir,
)

logger = get_logger(__name__)

# Files setup.sh places in the weights dir: the upstream model code and the bundled checkpoints.
CODE_DIRNAME = "RibonanzaNet"
CONFIG_RELPATH = os.path.join("configs", "pairwise.yaml")
BUNDLED_CHECKPOINTS = {"ribonanzanet": "RibonanzaNet.pt"}
# RibonanzaNet's tokenizer (rnet-inference src/utils.py RNA_Dataset); token 4 is padding.
TOKENS = {nucleotide: index for index, nucleotide in enumerate("ACGU")}


class RibonanzaNetModel:
    """Lazily loaded RibonanzaNet reactivity model."""

    def __init__(self) -> None:
        """Initialize without loading weights."""
        self._model: Any = None
        self.checkpoint: str | None = None
        self.device = "cpu"

    def load(self, checkpoint: str, device: str) -> None:
        """Build the network from the upstream config and load the checkpoint."""
        if self._model is not None and self.checkpoint == checkpoint:
            self.to_device(device)
            return
        import torch
        import yaml

        weights_dir = require_weights_dir("ribonanzanet")
        code_dir = os.path.join(weights_dir, CODE_DIRNAME)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        path = (
            os.path.join(weights_dir, BUNDLED_CHECKPOINTS[checkpoint])
            if checkpoint in BUNDLED_CHECKPOINTS
            else checkpoint
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(f"ribonanzanet: checkpoint not found: {path}")

        logger.update_status("Loading RibonanzaNet weights")
        with open(os.path.join(code_dir, CONFIG_RELPATH)) as handle:
            config = SimpleNamespace(**yaml.safe_load(handle))
        # The upstream constructor prints progress; keep stdout clean for the worker protocol.
        with contextlib.redirect_stdout(sys.stderr):
            from Network import RibonanzaNet  # type: ignore[import-not-found]

            model = RibonanzaNet(config)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        self._model = model.to(device)
        self.checkpoint = checkpoint
        self.device = device

    def to_device(self, device: str) -> None:
        """Move the loaded model to another device."""
        if self._model is not None and device != self.device:
            self._model = move_model_to_device(self._model, self.device, device)
        self.device = device

    def predict(self, sequences: list[str]) -> list[dict[str, list[float]]]:
        """Return the 2A3 and DMS profile of each sequence, one forward pass per sequence."""
        import torch

        profiles = []
        for sequence in StatusCounter(logger, "Predicting reactivity %d/%d", sequences):
            tokens = torch.tensor(
                [[TOKENS[nucleotide] for nucleotide in sequence]], dtype=torch.long, device=self.device
            )
            with torch.inference_mode():
                output = self._model(tokens, torch.ones_like(tokens))[0].float().cpu()
            if tuple(output.shape) != (len(sequence), 2):
                raise ValueError(f"ribonanzanet: unexpected output shape {tuple(output.shape)}")
            if not torch.isfinite(output).all():
                raise ValueError("ribonanzanet: non-finite reactivity prediction")
            profiles.append({"reactivity_2a3": output[:, 0].tolist(), "reactivity_dms": output[:, 1].tolist()})
        return profiles


# ============================================================================
# Dispatch
# ============================================================================
_model: RibonanzaNetModel | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    operation = input_dict["operation"]
    if operation != "predict_reactivity":
        raise ValueError(f"ribonanzanet: unknown operation {operation!r}; valid: ['predict_reactivity']")
    if _model is None:
        _model = RibonanzaNetModel()
    _model.load(input_dict["model_checkpoint"], input_dict["device"])
    return {"profiles": _model.predict(input_dict["sequences"])}


def to_device(device: str) -> dict[str, Any]:
    """Move the persistent model to ``device``."""
    if _model is not None and _model._model is not None:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory for the model's device."""
    device = _model.device if _model is not None else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        request = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(request), handle)
