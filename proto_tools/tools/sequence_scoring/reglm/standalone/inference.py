"""regLM yeast promoter regression-oracle inference for the standalone environment."""

import json
import logging
import os
import sys
from typing import Any

from standalone_helpers import get_logger, require_weights_dir, serialize_output, set_torch_seed

logger = get_logger(__name__)

# Bundled name -> checkpoint file under the reglm weights directory (fetched by setup.sh from
# Zenodo record 12668907, yeast_promoters/03_regression_separate/). Keys match the host-side
# REGLM_BUNDLED_CHECKPOINTS.
_BUNDLED_CHECKPOINTS: dict[str, str] = {
    "complex": "yeast_regression_separate/yeast_regression_separate_complex.ckpt",
    "defined": "yeast_regression_separate/yeast_regression_separate_defined.ckpt",
}


def _resolve_checkpoint(model_checkpoint: str) -> str:
    """Map a bundled name to its file in the weights directory; anything else is a path."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        path = os.path.join(require_weights_dir("reglm"), _BUNDLED_CHECKPOINTS[model_checkpoint])
    else:
        path = os.path.expanduser(model_checkpoint)
    if not os.path.isfile(path):
        known = ", ".join(sorted(_BUNDLED_CHECKPOINTS))
        raise FileNotFoundError(
            f"reglm: checkpoint not found at {path!r} (model_checkpoint={model_checkpoint!r}); use a bundled "
            f"name ({known}) and re-run setup.sh, or pass a path to a reglm.regression.EnformerModel .ckpt"
        )
    return path


class RegLMRegressionModel:
    """Lazily loaded ``reglm.regression.EnformerModel``."""

    def __init__(self) -> None:
        """Initialize an unloaded model wrapper."""
        self.model: Any = None
        self.checkpoint: str | None = None
        self.device: str = "cpu"

    def load(self, model_checkpoint: str, device: str) -> None:
        """Load the checkpoint with upstream's Lightning loader, reusing it when unchanged."""
        path = _resolve_checkpoint(model_checkpoint)
        if self.model is not None and self.checkpoint == path:
            self.to_device(device)
            return
        from reglm.regression import EnformerModel  # type: ignore[import-not-found]

        logger.update_status("Loading regLM regression model")
        self.model = EnformerModel.load_from_checkpoint(path, map_location="cpu").eval()
        self.checkpoint = path
        self.device = "cpu"
        self.to_device(device)

    def to_device(self, device: str) -> None:
        """Move the loaded model to a device."""
        if self.model is not None and device != self.device:
            self.model = self.model.to(device)
        self.device = device

    def score(self, sequences: list[str], seq_len: int, batch_size: int) -> list[float]:
        """Predict expression, right-padding short sequences with N as upstream ``SeqDataset`` does."""
        import torch

        padded = [seq + "N" * (seq_len - len(seq)) for seq in sequences]
        logger.update_status(f"Scoring {len(padded)} sequences", level=logging.DEBUG)
        out: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(padded), batch_size):
                batch = _one_hot(padded[start : start + batch_size]).to(self.device)
                out.extend(float(x) for x in self.model.forward(batch).reshape(-1).tolist())
        return out


def _one_hot(sequences: list[str]) -> Any:
    """One-hot encode equal-length sequences with enformer-pytorch's own table (N is all zeros).

    Upstream ``str_to_one_hot`` reads strings with ``np.fromstring``, which NumPy 2 removed, so the
    same lookup table is indexed here from ``np.frombuffer`` codes.
    """
    import numpy as np
    import torch
    from enformer_pytorch.data import one_hot_embed

    codes = np.stack([np.frombuffer(seq.encode("ascii"), dtype=np.uint8) for seq in sequences])
    return one_hot_embed[torch.from_numpy(codes).long()]


_model = RegLMRegressionModel()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    set_torch_seed(input_dict.get("seed"))
    operation = input_dict["operation"]
    if operation != "score":
        raise ValueError(f"reglm: unknown operation {operation!r}; valid: ['score']")
    seq_len = int(input_dict["seq_len"])
    sequences = list(input_dict["sequences"])
    too_long = [len(seq) for seq in sequences if len(seq) > seq_len]
    if too_long:
        raise ValueError(f"reglm: sequences must be at most {seq_len} bp; got {too_long[0]}")
    _model.load(input_dict["model_checkpoint"], input_dict.get("device", "cpu"))
    return {"scores": _model.score(sequences, seq_len, max(1, int(input_dict.get("batch_size", 128))))}


def to_device(device: str) -> dict[str, Any]:
    """Move the model to the specified device."""
    _model.to_device(device)
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report memory usage; this toolkit runs on CPU."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("reglm: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
