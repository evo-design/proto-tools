"""GRACE standalone inference for venv execution."""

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

# Bundled checkpoint name -> directory setup.sh fills under the weights dir with one
# GRACE_model.<cell type>.ckpt per cell type. Keep in sync with setup.sh and GRACE_BUNDLED in the tool;
# any other model_checkpoint is a directory path.
_BUNDLED_CHECKPOINTS: dict[str, str] = {"fan2026": "fan2026"}
CELL_TYPES = ("K562", "GM12878")
_CHECKPOINT_FILE = "GRACE_model.{cell}.ckpt"
_SCALING_FILE = "activity_scaling.json"
# GRACE regresses standardized log2 fold changes: GraceDataModule.setup() z-scores the activity column of
# the training table with its mean and population standard deviation (all subsets, after its
# barcode_count >= 30 filter, which removes no rows from the released tables). These are those statistics
# for the released TF_motif_MPRA.<cell>.DEseq2_results.tsv tables at the pinned commit (57,178 K562 and
# 56,933 GM12878 rows), as GraceDataModule computes them; a custom checkpoint directory supplies its own in
# activity_scaling.json.
_BUNDLED_SCALING: dict[str, dict[str, float]] = {
    "K562": {"mean": 0.18436379467747666, "std": 0.8213915727712117},
    "GM12878": {"mean": 0.06642466585951604, "std": 0.3299407459975635},
}
# The checkpoints hold upstream's legacy TFMPRAModel weights; its unused channel LayerNorm is stripped.
_UNUSED_KEYS = {"LayerNorm.g", "LayerNorm.b"}
# 30 bp elements are scored inside a 50 bp window, as in training and upstream prediction.
_WINDOW = 50


def _checkpoint_root(name: str) -> Path:
    """Resolve the bundled name to its weights-dir directory, or anything else as a directory path."""
    if name in _BUNDLED_CHECKPOINTS:
        root = Path(require_weights_dir("grace")) / _BUNDLED_CHECKPOINTS[name]
        if not root.is_dir():
            raise FileNotFoundError(f"grace: bundled models {root} are missing; rebuild the env")
        return root
    root = Path(name).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"grace: model_checkpoint {name!r} is neither the bundled release "
            f"({', '.join(_BUNDLED_CHECKPOINTS)}) nor an existing checkpoint directory"
        )
    return root


def activity_scaling(name: str, root: Path) -> dict[str, dict[str, float]]:
    """Per-cell ``mean`` and ``std`` that map standardized predictions back to log2 fold change."""
    if name in _BUNDLED_CHECKPOINTS:
        return _BUNDLED_SCALING
    path = root / _SCALING_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"grace: {path} is missing; a custom checkpoint directory needs {_SCALING_FILE} with each cell "
            "type's training log2 fold change mean and std"
        )
    return json.loads(path.read_text())  # type: ignore[no-any-return]


def flank(sequences: list[str], reverse_complement: bool) -> tuple[Any, Any]:
    """One-hot the 50 bp flanked elements (then their reverse complements) with upstream's encoder.

    Returns the ``(2N or N, 4, 50)`` float tensor and the all-true key padding mask.
    """
    from grace.utility.utility import seq_augmentation  # type: ignore[import-not-found]

    one_hot, _, mask = seq_augmentation(
        sequences, [0.0] * len(sequences), out_len=_WINDOW, reverse_complement=reverse_complement
    )
    return one_hot.float(), mask


class GraceModels:
    """Lazily loaded GRACE models, one per cell type."""

    def __init__(self) -> None:
        """Start with no models loaded."""
        self.root: Path | None = None
        self.models: Any = None  # torch.nn.ModuleDict: cell type -> TFMPRAModel
        self.scaling: dict[str, dict[str, float]] = {}
        self.device: str = "cpu"

    def load(self, name: str, cell_types: list[str], device: str) -> None:
        """Load each requested cell type's model not yet loaded, then move all to ``device``."""
        import torch
        from grace.model.grace_legacy import TFMPRAModel, params  # type: ignore[import-not-found]

        root = _checkpoint_root(name)
        if self.models is None or self.root != root:
            self.root, self.models = root, torch.nn.ModuleDict()
            self.scaling = activity_scaling(name, root)
        for cell in cell_types:
            if cell in self.models:
                continue
            if cell not in self.scaling:
                raise ValueError(f"grace: no activity scaling for {cell} in {root / _SCALING_FILE}")
            path = root / _CHECKPOINT_FILE.format(cell=cell)
            logger.update_status(f"Loading GRACE {cell} model")
            # weights_only=False: Lightning checkpoints pickle callback state alongside the weights. The
            # bundled ones are SHA-256 checked by setup.sh.
            state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
            model = TFMPRAModel(params)
            missing, unexpected = model.load_state_dict(state, strict=False)
            if unexpected or set(missing) - _UNUSED_KEYS:
                raise ValueError(
                    f"grace: {path} does not match GRACE's TFMPRAModel (missing {sorted(set(missing) - _UNUSED_KEYS)}, "
                    f"unexpected {sorted(unexpected)})"
                )
            model.eval()
            model.requires_grad_(False)
            self.models[cell] = model.to(self.device)
        self.to_device(device)

    def to_device(self, device: str) -> None:
        """Move the loaded models to ``device``."""
        if self.models is None or self.device == device:
            self.device = device
            return
        self.models = move_model_to_device(self.models, self.device, device)
        self.device = device

    def score(
        self, sequences: list[str], cell_types: list[str], reverse_complement: bool, batch_size: int
    ) -> dict[str, list[float]]:
        """Predicted log2 fold change per cell type, optionally averaged with the reverse complement."""
        import torch

        logger.update_status(
            f"Scoring {len(sequences)} sequence{'s' if len(sequences) != 1 else ''}", level=logging.DEBUG
        )
        activity: dict[str, list[float]] = {cell: [] for cell in cell_types}
        with torch.inference_mode():
            for start in range(0, len(sequences), batch_size):
                chunk = sequences[start : start + batch_size]
                one_hot, mask = flank(chunk, reverse_complement)
                one_hot, mask = one_hot.to(self.device), mask.to(self.device)
                for cell in cell_types:
                    model = self.models[cell]
                    raw = model(one_hot, mask=mask, attn_mask=model.attn_mask.to(self.device)).reshape(-1)
                    if reverse_complement:
                        raw = (raw[: len(chunk)] + raw[len(chunk) :]) / 2
                    stats = self.scaling[cell]
                    activity[cell].extend((raw.double() * stats["std"] + stats["mean"]).cpu().tolist())
        return activity


_model = GraceModels()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    if operation != "score":
        raise ValueError(f"grace: unknown operation {operation!r}; valid: ['score']")
    cell_types = list(input_dict["cell_types"])
    unknown = set(cell_types) - set(CELL_TYPES)
    if unknown:
        raise ValueError(f"grace: unknown cell types {sorted(unknown)}; valid: {list(CELL_TYPES)}")
    sequences = [s.upper() for s in input_dict["sequences"]]
    _model.load(input_dict["model_checkpoint"], cell_types, input_dict["device"])
    activity = _model.score(
        sequences,
        cell_types,
        bool(input_dict.get("reverse_complement", True)),
        max(1, int(input_dict.get("batch_size", 1024))),
    )
    return {"activity": activity}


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
        raise ValueError("grace: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
