"""Saluki standalone runner for ToolInstance venv execution.

Builds basenji's RnaNN from the published train_gru params.json and restores each requested
model's human (model0) or mouse (model1) checkpoint, as basenji's saluki_test.py does. Inputs are
encoded as upstream's six tracks: one-hot ACGT, the codon-frame track (1 at the first nucleotide of
each codon) and the splice track (1 at each exon end), zero-padded at the 3' end to 12,288 nt and,
for longer transcripts, trimmed to the last 12,288 nt (basenji saluki_ssd.py set_rna_length).

Usage (called by ToolInstance, not directly):
    python inference.py <input.json> <output.json>
"""

import contextlib
import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)

_HEADS = {"human": 0, "mouse": 1}


def encode(transcript: dict[str, Any], length: int) -> Any:
    """Return the (length, 6) float32 Saluki input for one annotated transcript."""
    import numpy as np

    sequence = transcript["sequence"]
    tracks = np.zeros((len(sequence), 6), dtype="float32")
    codes = np.frombuffer(sequence.encode(), dtype=np.uint8)
    for channel, base in enumerate(b"ACGT"):
        tracks[codes == base, channel] = 1.0
    if transcript.get("cds_start") is not None:
        tracks[transcript["cds_start"] - 1 : transcript["cds_end"] : 3, 4] = 1.0
    for end in transcript.get("exon_ends", []):
        tracks[end - 1, 5] = 1.0
    if len(tracks) >= length:
        return tracks[-length:]
    return np.concatenate([tracks, np.zeros((length - len(tracks), 6), dtype="float32")])


class SalukiModels:
    """One RnaNN architecture plus the weights of every requested model for one species head."""

    def __init__(self) -> None:
        """Start unloaded; models are restored on first use."""
        self.key: tuple[Any, ...] | None = None
        self.model: Any = None
        self.seq_length = 0
        self.weights: list[Any] = []

    def load(self, models: list[str], species: str) -> None:
        """Build the network once and keep each requested model's weights, unless already loaded."""
        key = (tuple(models), species)
        if key == self.key:
            return
        from basenji import rnann  # type: ignore[import-not-found]

        weights_dir = require_weights_dir("saluki")
        with open(os.path.join(weights_dir, models[0], "params.json")) as f:
            params = json.load(f)["model"]
        logger.update_status(f"Loading {len(models)} Saluki model(s) ({species} head)")
        with contextlib.redirect_stdout(sys.stderr):  # RnaNN prints its model summary
            network = rnann.RnaNN(params)
        self.model, self.seq_length, self.weights = network.model, params["seq_length"], []
        for name in models:
            self.model.load_weights(os.path.join(weights_dir, name, f"model{_HEADS[species]}_best.h5"))
            self.weights.append(self.model.get_weights())
        self.key = key

    def predict(self, transcripts: list[dict[str, Any]]) -> list[list[float]]:
        """Return, per transcript, one prediction per loaded model."""
        import numpy as np

        inputs = np.stack([encode(t, self.seq_length) for t in transcripts])
        per_model = []
        for i, weights in enumerate(self.weights):
            logger.update_status(f"Predicting with model {i + 1}/{len(self.weights)}")
            self.model.set_weights(weights)
            per_model.append(self.model.predict(inputs, batch_size=64, verbose=0)[:, 0])
        predictions: list[list[float]] = np.stack(per_model, axis=1).astype("float64").tolist()
        return predictions


_models = SalukiModels()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict half-lives for each transcript with each requested model."""
    _models.load(list(input_dict["models"]), input_dict["species"])
    return {"predictions": _models.predict(input_dict["transcripts"])}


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
