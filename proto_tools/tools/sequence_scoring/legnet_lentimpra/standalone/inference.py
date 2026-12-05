"""MPRA-LegNet lentiMPRA standalone inference for venv execution."""

import json
import logging
import re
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

# Bundled checkpoint name -> directory setup.sh fills under the weights dir, holding one
# <cell type>/ subdirectory per cell type with its config.json and 90 checkpoints. Keep in sync with
# setup.sh and LEGNET_LENTIMPRA_BUNDLED in the tool; any other model_checkpoint is a directory path.
_BUNDLED_CHECKPOINTS: dict[str, str] = {"agarwal2025": "agarwal2025"}
CELL_TYPES = ("HepG2", "K562", "WTC11")
# lentiMPRA adapters around each 200 bp element in the training library (Agarwal et al. 2025, Table S3)
ADAPTER_5P = "AGGACCGGATCAACT"
ADAPTER_3P = "CATTGCGTGAACCGA"
_CHECKPOINT_NAME = re.compile(r"^best_model_test(\d+)_val(\d+)\.ckpt$")
# Upstream utils.CODES: one-hot channel order A, G, C, T; N is 0.25 in every channel.
_CHANNEL = {"A": 0, "G": 1, "C": 2, "T": 3}
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def _checkpoint_root(name: str) -> Path:
    """Resolve the bundled name to its weights-dir directory, or anything else as a directory path."""
    if name in _BUNDLED_CHECKPOINTS:
        root = Path(require_weights_dir("legnet_lentimpra")) / _BUNDLED_CHECKPOINTS[name]
        if not root.is_dir():
            raise FileNotFoundError(f"legnet_lentimpra: bundled models {root} are missing; rebuild the env")
        return root
    root = Path(name).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"legnet_lentimpra: model_checkpoint {name!r} is neither the bundled release "
            f"({', '.join(_BUNDLED_CHECKPOINTS)}) nor an existing checkpoint directory"
        )
    return root


def fold_checkpoints(cell_dir: Path) -> list[tuple[int, int, Path]]:
    """List ``(test fold, validation fold, path)`` for each ``best_model_test<k>_val<j>.ckpt`` in a cell dir."""
    found = []
    for path in cell_dir.iterdir():
        match = _CHECKPOINT_NAME.match(path.name)
        if match:
            found.append((int(match.group(1)), int(match.group(2)), path))
    if not found:
        raise FileNotFoundError(f"legnet_lentimpra: no best_model_test<k>_val<j>.ckpt files in {cell_dir}")
    return sorted(found)


def reverse_complement(sequence: str) -> str:
    """Reverse-complement a DNA sequence; N stays N (upstream ``utils.reverse_complement``)."""
    return sequence.translate(_COMPLEMENT)[::-1]


def one_hot(sequences: list[str]) -> Any:
    """Encode equal-length sequences as a float32 ``(N, 4, L)`` tensor, as upstream ``utils.encode_seq``."""
    import torch

    length = len(sequences[0])
    encoded = torch.zeros((len(sequences), 4, length), dtype=torch.float32)
    for row, sequence in enumerate(sequences):
        for position, base in enumerate(sequence):
            if base == "N":
                encoded[row, :, position] = 0.25
            else:
                encoded[row, _CHANNEL[base], position] = 1.0
    return encoded


class LegNetEnsemble:
    """Lazily loaded MPRA-LegNet cross-validation models, one ensemble per cell type."""

    def __init__(self) -> None:
        """Start with no models loaded."""
        self.root: Path | None = None
        self.models: Any = None  # torch.nn.ModuleDict: cell type -> ModuleList of checkpoints
        self.folds: dict[str, list[int]] = {}  # cell type -> test fold of each loaded checkpoint
        self.device: str = "cpu"

    def load(self, name: str, cell_types: list[str], device: str) -> None:
        """Load every checkpoint of each requested cell type not yet loaded, then move all to ``device``."""
        import torch
        from legnet_model import build_legnet  # type: ignore[import-not-found]

        root = _checkpoint_root(name)
        if self.models is None or self.root != root:
            self.root, self.models, self.folds = root, torch.nn.ModuleDict(), {}
        for cell in cell_types:
            if cell in self.folds:
                continue
            cell_dir = root / cell
            config = json.loads((cell_dir / "config.json").read_text())
            checkpoints = fold_checkpoints(cell_dir)
            logger.update_status(f"Loading MPRA-LegNet {cell} models")
            models = torch.nn.ModuleList()
            for _, _, path in checkpoints:
                # weights_only=False: the Lightning checkpoints also pickle optimizer and scheduler state
                # (torch classes only). The bundled ones come from the SHA-256-checked Zenodo archive.
                state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
                model = build_legnet(config)
                model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
                model.eval()
                model.requires_grad_(False)
                models.append(model.to(self.device))
            self.models[cell] = models
            self.folds[cell] = [test for test, _, _ in checkpoints]
        self.to_device(device)

    def to_device(self, device: str) -> None:
        """Move the loaded models to ``device``."""
        if self.models is None or self.device == device:
            self.device = device
            return
        self.models = move_model_to_device(self.models, self.device, device)
        self.device = device

    def score(
        self, sequences: list[str], cell_types: list[str], test_fold: int | None, batch_size: int
    ) -> tuple[dict[str, list[float]], int]:
        """Mean over the selected checkpoints of the forward/reverse-complement average, per cell type.

        Returns the per-cell predictions and the number of checkpoints averaged per cell type.
        """
        import torch

        by_length: dict[int, list[int]] = {}
        for index, sequence in enumerate(sequences):
            by_length.setdefault(len(sequence), []).append(index)
        activity: dict[str, list[float]] = {}
        num_models = 0
        logger.update_status(
            f"Scoring {len(sequences)} sequence{'s' if len(sequences) != 1 else ''}", level=logging.DEBUG
        )
        with torch.inference_mode():
            for cell in cell_types:
                members = [
                    model
                    for model, fold in zip(self.models[cell], self.folds[cell], strict=True)
                    if test_fold is None or fold == test_fold
                ]
                if not members:
                    raise ValueError(f"legnet_lentimpra: no {cell} checkpoints held out test fold {test_fold}")
                num_models = len(members)
                values = [0.0] * len(sequences)
                for indices in by_length.values():
                    for start in range(0, len(indices), batch_size):
                        chunk = indices[start : start + batch_size]
                        forward = one_hot([sequences[i] for i in chunk]).to(self.device)
                        reverse = one_hot([reverse_complement(sequences[i]) for i in chunk]).to(self.device)
                        total = torch.zeros(len(chunk), dtype=torch.float64, device=self.device)
                        for model in members:
                            total += ((model(forward) + model(reverse)) / 2).double()
                        for i, value in zip(chunk, (total / len(members)).cpu().tolist(), strict=True):
                            values[i] = value
                activity[cell] = values
        return activity, num_models


_model = LegNetEnsemble()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    if operation != "score":
        raise ValueError(f"legnet_lentimpra: unknown operation {operation!r}; valid: ['score']")
    cell_types = list(input_dict["cell_types"])
    unknown = set(cell_types) - set(CELL_TYPES)
    if unknown:
        raise ValueError(f"legnet_lentimpra: unknown cell types {sorted(unknown)}; valid: {list(CELL_TYPES)}")
    sequences = [s.upper() for s in input_dict["sequences"]]
    if input_dict.get("add_adapters", True):
        sequences = [ADAPTER_5P + s + ADAPTER_3P for s in sequences]
    _model.load(input_dict["model_checkpoint"], cell_types, input_dict["device"])
    activity, num_models = _model.score(
        sequences, cell_types, input_dict.get("test_fold"), max(1, int(input_dict.get("batch_size", 512)))
    )
    return {"activity": activity, "num_models": num_models}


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
        raise ValueError("legnet_lentimpra: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
