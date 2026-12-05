"""DREAM challenge sequence-to-expression models: standalone inference for venv execution."""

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
)

logger = get_logger(__name__)

# Bundled LegNet checkpoint name -> file setup.sh downloads into the weights dir. Keep in sync with
# setup.sh and DREAM_LEGNET_BUNDLED in the tool; any other model_checkpoint is a .pth path.
_LEGNET_BUNDLED: dict[str, str] = {"dream2022": "legnet_dream2022_model_80.pth"}
# DREAM library adapters around the random region (de Boer et al. 2020 pTpA library).
YEAST_5P_ADAPTER = "TGCATTTTTTTCACATC"
YEAST_3P_ADAPTER = "GGTTACGGCTGTT"
LEGNET_SEQSIZE = 150
# The 150 bp of the pTpA plasmid immediately 5' of the random region (upstream legnet/test.py
# ``PLASMID[INSERT_START - 150 : INSERT_START]``); it ends with YEAST_5P_ADAPTER.
YEAST_PLASMID_5P = (
    "AGTCCACTATTAAAGAACGTGGACTCCAACGTCAAAGGGCGAAAAACCGTCTATCAGGGCGATGGCCCACTACGT"
    "GAACCATCACCCTAATCAAGTGCTAGCAGGAATGATGCAAAAGGTTCCCGATTCGAACTGCATTTTTTTCACATC"
)
# Upstream CODES: one-hot channel order A, G, C, T; N is 0.25 in every channel.
_CHANNEL = {"A": 0, "G": 1, "C": 2, "T": 3}
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(sequence: str) -> str:
    """Reverse-complement a DNA sequence; N stays N."""
    return sequence.translate(_COMPLEMENT)[::-1]


def legnet_window(region: str) -> str:
    """Place a random region in LegNet's 150 bp plasmid window, as upstream ``preprocess_data``."""
    return (YEAST_PLASMID_5P + region + YEAST_3P_ADAPTER)[-LEGNET_SEQSIZE:]


def one_hot(sequences: list[str], n_channels: int = 4) -> Any:
    """Encode equal-length sequences as a float32 ``(N, n_channels, L)`` tensor, ACGT in channels 0-3."""
    import torch

    length = len(sequences[0])
    encoded = torch.zeros((len(sequences), n_channels, length), dtype=torch.float32)
    for row, sequence in enumerate(sequences):
        for position, base in enumerate(sequence):
            if base == "N":
                encoded[row, :4, position] = 0.25
            else:
                encoded[row, _CHANNEL[base], position] = 1.0
    return encoded


def _resolve_checkpoint(name: str, bundled: dict[str, str], toolkit_label: str) -> Path:
    """Resolve a bundled name to its weights-dir file, or anything else as a file path."""
    if name in bundled:
        path = Path(require_weights_dir("dream_models")) / bundled[name]
        if not path.is_file():
            raise FileNotFoundError(
                f"dream_models: bundled {toolkit_label} weights {path} are missing; rebuild the env"
            )
        return path
    path = Path(name).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"dream_models: {toolkit_label} model_checkpoint {name!r} is neither a bundled model "
            f"({', '.join(bundled)}) nor an existing file"
        )
    return path


class DreamModels:
    """Lazily loaded DREAM models, keyed by (model family, checkpoint path)."""

    def __init__(self) -> None:
        """Start with no models loaded."""
        self.models: dict[tuple[str, str], Any] = {}
        self.device: str = "cpu"

    def _get(self, family: str, path: Path, device: str) -> Any:
        import torch

        key = (family, str(path))
        if key not in self.models:
            if family == "legnet":
                from legnet_dream import SeqNN  # type: ignore[import-not-found]

                logger.update_status("Loading LegNet DREAM 2022 weights")
                model = SeqNN()
            else:
                raise ValueError(f"dream_models: unknown model family {family!r}")
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            model.eval()
            model.requires_grad_(False)
            self.models[key] = model.to(self.device)
        self.to_device(device)
        return self.models[key]

    def to_device(self, device: str) -> None:
        """Move the loaded models to ``device``."""
        if self.device != device:
            for key, model in self.models.items():
                self.models[key] = move_model_to_device(model, self.device, device)
        self.device = device

    def legnet_yeast(self, regions: list[str], checkpoint: str, batch_size: int, device: str) -> list[float]:
        """Forward/reverse-complement average of LegNet's expected bin, as upstream ``legnet/test.py``."""
        import torch

        model = self._get("legnet", _resolve_checkpoint(checkpoint, _LEGNET_BUNDLED, "LegNet"), device)
        windows = [legnet_window(region) for region in regions]
        logger.update_status(f"Scoring {len(windows)} sequence{'s' if len(windows) != 1 else ''}", level=logging.DEBUG)
        values: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(windows), batch_size):
                chunk = windows[start : start + batch_size]
                # Channels: A, G, C, T, reverse-strand flag, singleton flag (0: not an integer-bin read).
                forward = one_hot(chunk, 6)
                reverse = one_hot([reverse_complement(w) for w in chunk], 6)
                reverse[:, 4, :] = 1.0
                pred = (model(forward.to(self.device)) + model(reverse.to(self.device))) / 2
                values.extend(pred.double().cpu().tolist())
        return values


_model = DreamModels()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    batch_size = max(1, int(input_dict.get("batch_size", 1024)))
    if operation == "legnet_yeast":
        regions = [s.upper() for s in input_dict["regions"]]
        expression = _model.legnet_yeast(regions, input_dict["model_checkpoint"], batch_size, input_dict["device"])
        return {"expression": expression}
    raise ValueError(f"dream_models: unknown operation {operation!r}; valid: ['legnet_yeast']")


def to_device(device: str) -> dict[str, Any]:
    """Move models to the specified device."""
    _model.to_device(device)
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage."""
    from standalone_helpers import get_pytorch_memory_stats

    return get_pytorch_memory_stats(_model.device if _model.device != "cpu" else 0)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("dream_models: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
