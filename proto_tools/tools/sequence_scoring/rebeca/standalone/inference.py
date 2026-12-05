"""REBECA (Gilliot and Gorochowski 2024 5' UTR CNN-LSTM) standalone runner for ToolInstance venv execution.

The network is the ``CONVBILSTM`` class of the rebeca package (rebeca/model/sequence_model.py in
the Zenodo snapshot, MIT), restated here in plain PyTorch with the hyperparameters of the
published model (Supplementary Table S1; experiments/exp_142_rep_random/config.yml), so the
package and its torch_geometric dependency are not needed. Inputs are one-hot encoded exactly as
in the package's ``UTRMeanFluoDataset`` (A, C, G, U channels; T read as U).

Usage (called by ToolInstance, not directly):
    python inference.py <input.json> <output.json>
"""

import json
import os
import sys
from typing import Any

from standalone_helpers import get_logger, resolve_weights_dir

logger = get_logger(__name__)

UTR_LENGTH = 30
# rebeca/data/dataset.py encode_padding: mapping = dict(zip("ACGUZ", range(5))).
_ALPHABET = "ACGU"
# Bundled name -> file written by fetch_checkpoints.py.
_BUNDLED_CHECKPOINTS = {"kuo_all": "kuo_all.pth", "fepb": "fepb.pth"}


def one_hot(sequences: list[str]) -> Any:
    """Return a float32 (batch, 4, 30) one-hot tensor in A, C, G, U channel order."""
    import numpy as np
    import torch

    out = np.zeros((len(sequences), 4, UTR_LENGTH), dtype="float32")
    for i, seq in enumerate(sequences):
        for j, base in enumerate(seq.upper().replace("T", "U")):
            out[i, _ALPHABET.index(base), j] = 1.0
    return torch.from_numpy(out)


def build_model() -> Any:
    """Build rebeca's CONVBILSTM with the published hyperparameters (parameter names match its state dict)."""
    from torch import nn

    class ConvBiLSTM(nn.Module):  # type: ignore[misc, unused-ignore]
        """rebeca.model.sequence_model.CONVBILSTM with kernel_pool=1, layers_mlp=1, Sigmoid output."""

        def __init__(
            self, channels_cnn: int, layers_cnn: int, kernel_cnn: int, hidden_size_lstm: int, last_layer_scaler: float
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv1d(4, channels_cnn, kernel_size=kernel_cnn, padding="same")
            self.convs = nn.ModuleList(
                [
                    nn.Conv1d(channels_cnn, channels_cnn, kernel_size=kernel_cnn, padding="same")
                    for _ in range(layers_cnn)
                ]
            )
            self.lstm = nn.LSTM(channels_cnn, hidden_size_lstm, num_layers=1, batch_first=True, bidirectional=True)
            # build_mlp with num_layers=1: one Linear followed by the output activation.
            self.mlp = nn.Sequential(nn.Linear(2 * hidden_size_lstm, 1), nn.Sigmoid())
            self.llc = last_layer_scaler

        def forward(self, x: Any) -> Any:
            import torch.nn.functional as F

            x = F.relu(self.conv1(x))
            for conv in self.convs:
                x = F.leaky_relu(conv(x))
            _, (h_n, _) = self.lstm(x.permute(0, 2, 1))
            # Final forward and reverse hidden states, concatenated per sequence.
            h_n = h_n.permute(1, 0, 2).flatten(1)
            return self.llc * self.mlp(h_n)

    # param_architecture of the published CNN-LSTM (identical in every fine-tuning config).
    return ConvBiLSTM(channels_cnn=256, layers_cnn=2, kernel_cnn=8, hidden_size_lstm=50, last_layer_scaler=20.0)


def resolve_checkpoint(model_checkpoint: str) -> str:
    """Map a bundled name to its cached file, or return a user path after checking it exists."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        weights_dir = resolve_weights_dir("rebeca")
        path = os.path.join(weights_dir or "", _BUNDLED_CHECKPOINTS[model_checkpoint])
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"rebeca: bundled checkpoint {model_checkpoint!r} not found at {path}; rerun setup."
            )
        return path
    if not os.path.isfile(model_checkpoint):
        raise FileNotFoundError(
            f"rebeca: model_checkpoint {model_checkpoint!r} is neither a bundled name "
            f"({sorted(_BUNDLED_CHECKPOINTS)}) nor an existing .pth state dict."
        )
    return model_checkpoint


class RebecaModel:
    """One loaded REBECA checkpoint."""

    def __init__(self) -> None:
        """Start unloaded; the model is built on first use."""
        self.path: str | None = None
        self.model: Any = None

    def load(self, model_checkpoint: str) -> None:
        """Load ``model_checkpoint`` unless it is already loaded."""
        import torch

        path = resolve_checkpoint(model_checkpoint)
        if path == self.path:
            return
        logger.update_status(f"Loading REBECA checkpoint {model_checkpoint}")
        model = build_model()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        self.model, self.path = model, path

    def predict(self, sequences: list[str], batch_size: int) -> list[float]:
        """Return the predicted mean log-fluorescence for each 30 nt 5' UTR."""
        import torch

        out: list[float] = []
        with torch.no_grad():
            for start in range(0, len(sequences), batch_size):
                batch = one_hot(sequences[start : start + batch_size])
                out.extend(self.model(batch)[:, 0].tolist())
        return out


_model = RebecaModel()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict mean log-fluorescence for each sequence."""
    _model.load(input_dict["model_checkpoint"])
    sequences = input_dict["sequences"]
    logger.update_status(f"Scoring {len(sequences)} 5' UTR sequences")
    return {"log_fluorescence": _model.predict(sequences, int(input_dict["batch_size"]))}


# =============================================================================
# Device protocol
# =============================================================================
def to_device(device: str) -> dict[str, Any]:
    """The 1.2M-parameter model always runs on CPU; nothing to move."""
    return {"success": True, "device": device, "note": "CPU tool"}


def get_memory_stats() -> dict[str, Any]:
    """The model runs on CPU."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


# =============================================================================
# Entry point (called by ToolInstance)
# =============================================================================
if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    output = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(output, f)
