"""AkitaV2 standalone runner for ToolInstance venv execution.

Builds the published basenji SeqNN from a fold's params.json and restores the human (head 0)
or mouse (head 1) checkpoint, as in basenji's akita/v2 manuscript scripts.

Usage (called by ToolInstance, not directly):
    python inference.py <input.json> <output.json>
"""

import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, resolve_weights_dir

logger = get_logger(__name__)

_HEADS = {"human": 0, "mouse": 1}


def one_hot(sequence: str) -> Any:
    """One-hot encode in basenji's ACGT channel order; N (and anything else) is all zeros."""
    import numpy as np

    codes = np.frombuffer(sequence.encode(), dtype=np.uint8)
    out = np.zeros((len(sequence), 4), dtype="float32")
    for channel, base in enumerate(b"ACGT"):
        out[codes == base, channel] = 1.0
    return out


class AkitaV2Model:
    """One fold / species head of AkitaV2, with its optional augmentation ensemble."""

    def __init__(self) -> None:
        """Start unloaded; the model is built on first use."""
        self.key: tuple[Any, ...] | None = None
        self.predictor: Any = None

    def load(self, fold: str, species: str, ensemble_rc: bool, ensemble_shifts: list[int]) -> None:
        """Build the SeqNN for ``fold`` and restore the ``species`` head, unless already loaded."""
        key = (fold, species, ensemble_rc, tuple(ensemble_shifts))
        if key == self.key:
            return
        from basenji import seqnn  # type: ignore[import-not-found]

        weights_dir = resolve_weights_dir("akitav2")
        with open(os.path.join(weights_dir, f"{fold}_params.json")) as f:
            params = json.load(f)["model"]
        head = _HEADS[species]
        logger.update_status(f"Loading AkitaV2 {fold} ({species} head)")
        model = seqnn.SeqNN(params)
        model.restore(os.path.join(weights_dir, f"{fold}_model{head}_best.h5"), head_i=head)
        model.build_ensemble(ensemble_rc, list(ensemble_shifts))
        self.predictor = model.ensemble if (ensemble_rc or len(ensemble_shifts) > 1) else model.model
        self.key = key

    def predict(self, sequences: list[str]) -> list[list[list[float]]]:
        """Return, per sequence, a (targets, upper-triangle) nested list."""
        out = []
        for i, seq in enumerate(sequences):
            logger.update_status(f"Predicting contact maps {i + 1}/{len(sequences)}")
            pred = self.predictor.predict(one_hot(seq)[None], verbose=0)[0]
            out.append(pred.T.astype("float32").tolist())
        return out


_model = AkitaV2Model()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict upper-triangle contact maps for each 1,310,720 bp sequence."""
    _model.load(
        input_dict["model_checkpoint"],
        input_dict["species"],
        bool(input_dict["ensemble_rc"]),
        [int(s) for s in input_dict["ensemble_shifts"]],
    )
    return {"upper_tri": _model.predict(input_dict["sequences"])}


# =============================================================================
# Device protocol
# =============================================================================
def to_device(device: str) -> dict[str, Any]:
    """TensorFlow places the model itself; nothing to move."""
    return {"success": True, "device": device, "note": "TensorFlow manages placement"}


def get_memory_stats() -> dict[str, Any]:
    """The CPU build of TensorFlow is installed, so there is no GPU memory to report."""
    return {"available": False, "framework": "cpu", "note": "CPU TensorFlow"}


# =============================================================================
# Entry point (called by ToolInstance)
# =============================================================================
if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    output = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(output, f)
