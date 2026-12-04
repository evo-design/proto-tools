"""Jores 2021 plant promoter CNN standalone inference for venv execution."""

import json
import logging
import sys
from pathlib import Path
from typing import Any

from standalone_helpers import (
    get_logger,
    move_model_to_device,
    require_weights_dir,
    serialize_output,
    set_torch_seed,
)

logger = get_logger(__name__)

# Bundled checkpoint name -> file setup.sh extracts into the weights dir. Each is the best trial for
# its system in EUGENe's jores21 benchmark (Zenodo record 7140083, EI/performance_summary.tsv):
# leaf is an ssHybrid, proto and combined are Jores21CNNs. Keep in sync with setup.sh and
# JORES_CNN_SYSTEMS in the tool; any other model_checkpoint is a path to the user's own checkpoint.
_BUNDLED_CHECKPOINTS: dict[str, str] = {
    "leaf": "jores21_leaf_ssHybrid_trial5.ckpt",
    "proto": "jores21_proto_Jores21CNN_trial2.ckpt",
    "combined": "jores21_combined_Jores21CNN_trial3.ckpt",
}
SEQUENCE_LENGTH = 170
# EUGENe's one-hot order; any other character (N) encodes as all zeros, as upstream ohe_seqs does.
_ALPHABET = "ACGT"


def _checkpoint_path(name: str) -> Path:
    """Resolve a bundled checkpoint name to its file in the weights dir, or anything else as a path."""
    if name in _BUNDLED_CHECKPOINTS:
        path = Path(require_weights_dir("jores_cnn")) / _BUNDLED_CHECKPOINTS[name]
        if not path.is_file():
            raise FileNotFoundError(f"jores_cnn: bundled checkpoint {path} is missing; rebuild the env to download it")
        return path
    path = Path(name).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"jores_cnn: model_checkpoint {name!r} is neither a bundled model "
            f"({', '.join(_BUNDLED_CHECKPOINTS)}) nor an existing checkpoint file"
        )
    return path


def one_hot(sequences: list[str]) -> Any:
    """Encode sequences as a float32 ``(N, 4, L)`` tensor in A, C, G, T order."""
    import torch

    index = {base: i for i, base in enumerate(_ALPHABET)}
    encoded = torch.zeros((len(sequences), len(_ALPHABET), SEQUENCE_LENGTH), dtype=torch.float32)
    for row, sequence in enumerate(sequences):
        if len(sequence) != SEQUENCE_LENGTH:
            raise ValueError(f"jores_cnn: sequences must be {SEQUENCE_LENGTH} bp, got {len(sequence)}")
        for position, base in enumerate(sequence.upper()):
            if base in index:
                encoded[row, index[base], position] = 1.0
    return encoded


class JoresCNNModel:
    """Lazily loaded EUGENe Jores 2021 model."""

    def __init__(self) -> None:
        """Start with no checkpoint loaded."""
        self.model: Any = None
        self.name: str | None = None
        self.device: str | None = None

    def load(self, name: str, device: str) -> None:
        """Load the bundled checkpoint ``name`` (reusing it if already loaded) and move it to ``device``."""
        if self.model is not None and self.name == name:
            self.to_device(device)
            return
        import torch
        from jores_models import build_model  # type: ignore[import-not-found]

        path = _checkpoint_path(name)
        logger.update_status("Loading Jores CNN weights")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(dict(checkpoint["hyper_parameters"]))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        model.requires_grad_(False)
        self.model, self.name, self.device = model, name, None
        self.to_device(device)

    def to_device(self, device: str) -> None:
        """Move the loaded model to ``device``."""
        if self.model is None or self.device == device:
            return
        self.model = move_model_to_device(self.model, self.device or "cpu", device)
        self.device = device

    def score(self, sequences: list[str], batch_size: int, num_passes: int) -> list[float]:
        """Predict one enrichment per sequence, averaged over ``num_passes`` forward passes.

        Only a Jores21CNN (``biconv``) is stochastic at inference, so a Hybrid runs one pass.
        """
        import torch

        passes = num_passes if hasattr(self.model, "biconv") else 1
        logger.update_status(
            f"Scoring {len(sequences)} sequence{'s' if len(sequences) != 1 else ''}", level=logging.DEBUG
        )
        predictions: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(sequences), batch_size):
                batch = one_hot(sequences[start : start + batch_size]).to(self.device)
                total = self.model(batch)[:, 0].float()
                for _ in range(passes - 1):
                    total = total + self.model(batch)[:, 0].float()
                predictions.extend((total / passes).cpu().tolist())
        return predictions


_model = JoresCNNModel()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    if operation != "score":
        raise ValueError(f"jores_cnn: unknown operation {operation!r}; valid: ['score']")
    _model.load(input_dict["model_checkpoint"], input_dict["device"])
    # Seed after loading, so a call that builds the model draws the same dropout masks as later calls
    set_torch_seed(input_dict.get("seed"))
    return {
        "enrichment": _model.score(
            input_dict["sequences"],
            max(1, int(input_dict.get("batch_size", 1))),
            max(1, int(input_dict.get("num_dropout_passes", 1))),
        )
    }


def to_device(device: str) -> dict[str, Any]:
    """Move model to the specified device."""
    _model.to_device(device)
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage."""
    from standalone_helpers import get_pytorch_memory_stats

    return get_pytorch_memory_stats(_model.device or 0)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("jores_cnn: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
