"""PARM standalone inference over a user-staged copy of the upstream repository."""

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

from standalone_helpers import get_logger, require_weights_dir, serialize_output

logger = get_logger(__name__)

# The cell lines upstream ships pre-trained models for; ``setup.sh`` checks the same list.
PARM_CELL_TYPES = ("AGS", "HAP1", "HCT116", "HEK293", "HepG2", "K562", "LNCaP", "MCF7", "U2OS")
BUNDLED_MODEL = "parm"
PRETRAINED_SUBDIR = "pre_trained_models"
# The upstream release this wrapper was developed and checked against (vansteensellab/PARM 260a2708).
DEVELOPED_AGAINST_VERSION = "0.2.6"
# ``parm predict`` defaults for the pre-trained models (``--filter_size``, ``--type_loss``).
FILTER_SIZE = 125
TYPE_LOSS = "poisson"


def staged_root() -> Path:
    """Return the staged PARM repository root (the managed cache or ``PROTO_PARM_WEIGHTS_DIR``)."""
    root = Path(require_weights_dir("parm"))
    if not (root / "PARM" / "PARM_utils_load_model.py").is_file():
        raise FileNotFoundError(
            f"parm: no PARM package at {root / 'PARM'}; stage the upstream repository there "
            "(see the toolkit's SETUP.md) or set PROTO_PARM_WEIGHTS_DIR to its root"
        )
    return root


def staged_version(root: Path) -> str | None:
    """Read ``__version__`` from the staged ``PARM/version.py`` without importing it."""
    version_file = root / "PARM" / "version.py"
    if not version_file.is_file():
        return None
    match = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", version_file.read_text())
    return match.group(1) if match else None


def model_dirs(root: Path, model_checkpoint: str, cell_types: list[str]) -> dict[str, Path]:
    """Resolve one fold directory per requested cell type.

    Args:
        root (Path): The staged PARM repository root.
        model_checkpoint (str): ``"parm"`` for the staged pre-trained models, or a directory
            holding one ``<cell>/`` folder of ``*.parm`` folds per cell type.
        cell_types (list[str]): Requested cell types.

    Returns:
        dict[str, Path]: Fold directory for each cell type, in request order.
    """
    base = root / PRETRAINED_SUBDIR if model_checkpoint == BUNDLED_MODEL else Path(model_checkpoint).expanduser()
    if not base.is_dir():
        raise FileNotFoundError(f"parm: model directory does not exist: {base}")
    resolved = {}
    for cell in cell_types:
        cell_dir = base / cell
        if not cell_dir.is_dir():
            raise FileNotFoundError(f"parm: no {cell} model folder at {cell_dir}")
        resolved[cell] = cell_dir
    return resolved


def fold_files(cell_dir: Path) -> list[Path]:
    """List a model's ``*.parm`` fold files, enforcing upstream's one-prefix rule.

    ``parm predict`` loads every ``.parm`` file in the model directory and refuses folds whose
    ``<prefix>_fold`` names disagree. The files are sorted so the fold average is reproducible.
    """
    folds = sorted(path for path in cell_dir.iterdir() if path.name.endswith(".parm"))
    if not folds:
        raise ValueError(f"parm: no model files (.parm) found in {cell_dir}")
    prefixes = {path.name.split("_fold")[0] for path in folds}
    if len(prefixes) != 1:
        raise ValueError(f"parm: fold files in {cell_dir} have different model prefixes: {sorted(prefixes)}")
    return folds


class PARMModels:
    """The fold models for each requested cell type, loaded with upstream's own code."""

    def __init__(self) -> None:
        """Initialize with nothing loaded."""
        self.models: dict[str, list[Any]] = {}
        self.key: tuple[str, str] | None = None
        self.device: str | None = None
        self.version: str | None = None
        self._upstream: Any = None

    def _import_upstream(self, root: Path) -> Any:
        """Import the staged ``PARM`` package (its model loader and one-hot encoder)."""
        if self._upstream is None:
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from PARM import PARM_predict, PARM_utils_load_model

            self._upstream = (PARM_utils_load_model.load_PARM, PARM_predict.sequence_to_onehot)
            self.version = staged_version(root)
            if self.version != DEVELOPED_AGAINST_VERSION:
                logger.warning(
                    "Staged PARM version %s differs from %s, which this wrapper was checked against",
                    self.version,
                    DEVELOPED_AGAINST_VERSION,
                )
        return self._upstream

    def load(self, *, model_checkpoint: str, cell_types: list[str], device: str) -> None:
        """Load every fold of each requested cell type, reusing models already loaded."""
        root = staged_root()
        load_parm, _ = self._import_upstream(root)
        key = (str(root), model_checkpoint)
        if self.key != key:
            self.models = {}
            self.key = key
        missing = [cell for cell in cell_types if cell not in self.models]
        if missing:
            logger.update_status("Loading PARM models")
            for cell, cell_dir in model_dirs(root, model_checkpoint, missing).items():
                # load_PARM moves a model to CUDA itself whenever CUDA is visible; to_device below
                # puts it where the config asked.
                self.models[cell] = [
                    load_parm(str(path), filter_size=FILTER_SIZE, train=False, type_loss=TYPE_LOSS).eval()
                    for path in fold_files(cell_dir)
                ]
            self.device = None
        self.to_device(device)

    def to_device(self, device: str) -> None:
        """Move every loaded fold model to ``device``."""
        if not self.models or self.device == device:
            return
        for folds in self.models.values():
            for model in folds:
                model.to(device)
        self.device = device

    def score(
        self, *, sequences: list[str], cell_types: list[str], max_length: int, batch_size: int
    ) -> list[dict[str, float]]:
        """Return the fold-averaged prediction of each cell type for each sequence.

        Mirrors ``PARM_predict.get_prediction``: upstream's ``sequence_to_onehot`` centers each
        sequence and zero-pads both flanks to ``max_length``, and the fold outputs are averaged with
        ``numpy.mean`` in float32.
        """
        import numpy as np
        import torch

        _, sequence_to_onehot = self._upstream
        too_long = [len(seq) for seq in sequences if len(seq) > max_length]
        if too_long:
            raise ValueError(f"parm: sequences must be at most {max_length} bp; got {too_long[0]}")

        logger.update_status(f"Scoring {len(sequences)} sequences", level=logging.DEBUG)
        per_cell: dict[str, list[float]] = {cell: [] for cell in cell_types}
        with torch.inference_mode():
            for start in range(0, len(sequences), batch_size):
                batch = sequences[start : start + batch_size]
                onehot = torch.tensor(np.float32(sequence_to_onehot(batch, L_max=max_length))).permute(0, 2, 1)
                onehot = onehot.to(self.device or "cpu")
                for cell in cell_types:
                    fold_scores = [model(onehot).cpu().numpy() for model in self.models[cell]]
                    per_cell[cell].extend(float(value) for value in np.mean(fold_scores, axis=0).reshape(-1))
        return [{cell: per_cell[cell][index] for cell in cell_types} for index in range(len(sequences))]


_models = PARMModels()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    if operation != "score":
        raise ValueError(f"parm: unknown operation {operation!r}; valid: ['score']")

    cell_types = list(input_dict["cell_types"])
    unsupported = sorted(set(cell_types) - set(PARM_CELL_TYPES))
    if unsupported:
        raise ValueError(f"parm: unsupported cell_types: {unsupported}")

    _models.load(model_checkpoint=input_dict["model_checkpoint"], cell_types=cell_types, device=input_dict["device"])
    scores = _models.score(
        sequences=input_dict["sequences"],
        cell_types=cell_types,
        max_length=int(input_dict["max_length"]),
        batch_size=max(1, int(input_dict.get("batch_size", 1))),
    )
    return {"scores": scores, "parm_version": _models.version}


def to_device(device: str) -> dict[str, Any]:
    """Move the loaded models to the specified device."""
    _models.to_device(device)
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage."""
    from standalone_helpers import get_pytorch_memory_stats

    return get_pytorch_memory_stats(_models.device or 0)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("parm: usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
