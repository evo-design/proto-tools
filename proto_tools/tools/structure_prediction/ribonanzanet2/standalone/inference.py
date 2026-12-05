"""Standalone RibonanzaNet2 inference: 2A3/DMS reactivity and secondary structure."""

import contextlib
import json
import math
import os
import sys
import tempfile
from glob import glob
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

# Files the user stages in the weights dir (SETUP.md): the Kaggle model
# shujun717/ribonanzanet2/PyTorch/alpha/1 at the top level, and the Kaggle dataset
# shujun717/rnet2-alpha-ss-weights under ss/.
CONFIG_FILENAME = "pairwise.yaml"
REACTIVITY_CHECKPOINTS = {"alpha": "pytorch_model_fsdp.bin"}
SS_CHECKPOINTS = {"alpha-ss": "ss"}
# RibonanzaNet tokenizer from the upstream notebooks (RNA_Dataset); token 4 is padding.
TOKENS = {nucleotide: index for index, nucleotide in enumerate("ACGU")}
# The decoder emits 10 channels; the upstream notebook labels channel 0 as 2A3 and 1 as DMS.
CHANNEL_2A3, CHANNEL_DMS = 0, 1
# Upstream 2D notebook: pairs with |i - j| < 4 are masked before Hungarian decoding.
MIN_PAIR_SEPARATION = 4


def _import_network(weights_dir: str) -> Any:
    """Import the staged upstream Network.py, keeping its constructor prints off stdout."""
    if weights_dir not in sys.path:
        sys.path.insert(0, weights_dir)
    from Network import RibonanzaNet  # type: ignore[import-not-found]

    return RibonanzaNet


def _load_config(weights_dir: str) -> SimpleNamespace:
    import yaml

    with open(os.path.join(weights_dir, CONFIG_FILENAME)) as handle:
        return SimpleNamespace(**yaml.safe_load(handle))


def _build_ss_class(base: Any) -> Any:
    """Return the secondary-structure head from the rnet2-alpha-2d-structure-inference notebook."""
    import torch.nn as nn

    class FinetunedRibonanzaNet(base):  # type: ignore[misc]
        """RibonanzaNet2 backbone with the pairwise contact head (upstream finetuned_RibonanzaNet)."""

        def __init__(self, config: SimpleNamespace) -> None:
            config.dropout = 0.1
            config.use_grad_checkpoint = True
            super().__init__(config)
            self.dropout = nn.Dropout(0.0)
            self.ct_predictor = nn.Sequential(
                nn.LayerNorm(config.pairwise_dimension), nn.Linear(config.pairwise_dimension, 1)
            )

        def forward(self, src: Any) -> Any:
            import torch

            _, pairwise = self.get_embeddings(src, torch.ones_like(src).long().to(src.device))
            pairwise = pairwise + pairwise.permute(0, 2, 1, 3)
            return self.ct_predictor(self.dropout(pairwise)).squeeze(-1)

    return FinetunedRibonanzaNet


class RibonanzaNet2Models:
    """Lazily loaded RibonanzaNet2 reactivity model and secondary-structure ensemble."""

    def __init__(self) -> None:
        """Initialize without loading weights."""
        self.models: list[Any] = []
        self.model_names: list[str] = []
        self.key: tuple[str, str] | None = None
        self.device = "cpu"

    def load(self, operation: str, checkpoint: str, device: str) -> None:
        """Build the network(s) for ``operation`` and load ``checkpoint``."""
        if self.models and self.key == (operation, checkpoint):
            self.to_device(device)
            return
        import torch

        weights_dir = require_weights_dir("ribonanzanet2")
        if operation == "predict_reactivity":
            bundled = REACTIVITY_CHECKPOINTS
            paths = [os.path.join(weights_dir, bundled[checkpoint])] if checkpoint in bundled else [checkpoint]
        else:
            if checkpoint in SS_CHECKPOINTS:
                paths = sorted(glob(os.path.join(weights_dir, SS_CHECKPOINTS[checkpoint], "*.pt")))
                if not paths:
                    raise FileNotFoundError(
                        f"ribonanzanet2: no secondary-structure weights (*.pt) in {weights_dir}/ss; "
                        "stage the rnet2-alpha-ss-weights dataset there (see SETUP.md)"
                    )
            else:
                paths = [checkpoint]
        for path in paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"ribonanzanet2: checkpoint not found: {path}")

        logger.update_status("Loading RibonanzaNet2 weights")
        self.models, self.model_names = [], []
        # The upstream constructor prints progress; keep stdout clean for the worker protocol.
        with contextlib.redirect_stdout(sys.stderr):
            network = _import_network(weights_dir)
            model_class = network if operation == "predict_reactivity" else _build_ss_class(network)
            for path in paths:
                model = model_class(_load_config(weights_dir))
                model.load_state_dict(torch.load(path, map_location="cpu"))
                model.eval()
                self.models.append(model.to(device))
                self.model_names.append(os.path.basename(path))
        self.key = (operation, checkpoint)
        self.device = device

    def to_device(self, device: str) -> None:
        """Move the loaded models to another device."""
        if self.models and device != self.device:
            self.models = [move_model_to_device(model, self.device, device) for model in self.models]
        self.device = device

    def _tokens(self, sequence: str) -> Any:
        import torch

        return torch.tensor([[TOKENS[nucleotide] for nucleotide in sequence]], dtype=torch.long, device=self.device)

    def predict_reactivity(self, sequences: list[str]) -> list[dict[str, list[float]]]:
        """Return the 2A3 and DMS profile of each sequence, one forward pass per sequence."""
        import torch

        profiles = []
        for sequence in StatusCounter(logger, "Predicting reactivity %d/%d", sequences):
            tokens = self._tokens(sequence)
            with torch.no_grad():
                output = self.models[0](tokens, torch.ones_like(tokens))[0].float().cpu()
            if output.ndim != 2 or output.shape[0] != len(sequence) or output.shape[1] <= CHANNEL_DMS:
                raise ValueError(f"ribonanzanet2: unexpected output shape {tuple(output.shape)}")
            if not torch.isfinite(output[:, : CHANNEL_DMS + 1]).all():
                raise ValueError("ribonanzanet2: non-finite reactivity prediction")
            profiles.append(
                {
                    "reactivity_2a3": output[:, CHANNEL_2A3].tolist(),
                    "reactivity_dms": output[:, CHANNEL_DMS].tolist(),
                }
            )
        return profiles

    def predict_structure(
        self, sequences: list[str], theta: float, min_len_helix: int, return_pair_probabilities: bool
    ) -> list[dict[str, Any]]:
        """Pick the most confident ensemble member per sequence, then decode pairs with arnie's Hungarian."""
        import numpy as np
        import torch

        hungarian = _import_hungarian()
        structures = []
        for sequence in StatusCounter(logger, "Predicting structure %d/%d", sequences):
            tokens = self._tokens(sequence)
            best_confidence, best_index = -math.inf, 0
            best_pred: Any = None
            with torch.no_grad():
                for index, model in enumerate(self.models):
                    pred = model(tokens).sigmoid()
                    confident = pred[pred > 0.5]
                    confidence = float(confident.mean()) if confident.numel() else -math.inf
                    if best_pred is None or confidence > best_confidence:
                        best_confidence, best_index, best_pred = confidence, index, pred
            # float32, as upstream passes pred.cpu().numpy() to the decoder.
            bpp = best_pred[0].float().cpu().numpy()
            if bpp.shape != (len(sequence), len(sequence)) or not np.isfinite(bpp).all():
                raise ValueError(f"ribonanzanet2: unexpected pair-probability matrix {bpp.shape}")
            dot_bracket, pairs = hungarian(_mask_near_diagonal(bpp), theta=theta, min_len_helix=min_len_helix)
            pairs = sorted((int(i), int(j)) for i, j in pairs)
            global_ef1, crossed_ef1 = _expected_f1(pairs, bpp)
            structures.append(
                {
                    "dot_bracket": dot_bracket,
                    "base_pairs": [[i + 1, j + 1] for i, j in pairs],
                    "confidence": best_confidence if math.isfinite(best_confidence) else None,
                    "global_ef1": global_ef1,
                    "crossed_pair_ef1": crossed_ef1,
                    "selected_model": self.model_names[best_index],
                    "pair_probabilities": bpp.tolist() if return_pair_probabilities else None,
                }
            )
        return structures


def _import_hungarian() -> Any:
    """Import arnie's Hungarian decoder; arnie needs an ARNIEFILE even when no folding package is used."""
    if not os.environ.get("ARNIEFILE"):
        tmp_dir = tempfile.mkdtemp(prefix="arnie_")
        arnie_file = os.path.join(tmp_dir, "arnie_file.txt")
        with open(arnie_file, "w") as handle:
            handle.write(f"TMP: {tmp_dir}\n")
        os.environ["ARNIEFILE"] = arnie_file
    from arnie.pk_predictors import _hungarian  # type: ignore[import-not-found]

    return _hungarian


def _mask_near_diagonal(bpp: Any) -> Any:
    """Zero pairs closer than MIN_PAIR_SEPARATION, as the upstream notebook's mask_diagonal does."""
    import numpy as np

    index = np.arange(bpp.shape[0])
    masked = bpp.copy()
    masked[np.abs(index[:, None] - index[None, :]) < MIN_PAIR_SEPARATION] = 0
    return masked


def _crossed_pairs(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the pairs that cross at least one other pair (upstream detect_crossed_pairs)."""
    crossed = set()
    for a, (i1, j1) in enumerate(pairs):
        for i2, j2 in pairs[a + 1 :]:
            if i1 < i2 < j1 < j2 or i2 < i1 < j2 < j1:
                crossed.update({(i1, j1), (i2, j2)})
    return sorted(crossed)


def _expected_f1(pairs: list[tuple[int, int]], bpp: Any) -> tuple[float, float | None]:
    """Expected F1 of the decoded pairs under ``bpp`` (upstream EA_eF1_model), global and crossed-pair."""
    crossed = _crossed_pairs(pairs)
    global_ef1 = _score_expected(pairs, bpp, for_cross=False)
    return global_ef1, (_score_expected(crossed, bpp, for_cross=True) if crossed else None)


def _score_expected(pairs: list[tuple[int, int]], bpp: Any, for_cross: bool) -> float:
    import numpy as np

    n = bpp.shape[0]
    predicted = np.zeros((n, n))
    for i, j in pairs:
        predicted[i, j] = 1
    predicted = predicted + predicted.T
    mask = np.ones((n, n))
    if for_cross:
        residues = sorted(residue for pair in pairs for residue in pair)
        mask = np.zeros((n, n))
        mask[:, residues] = 1
        mask[residues, :] = 1
    upper = np.triu_indices(n)
    pred_m, probs, mask_u = predicted[upper], bpp[upper], mask[upper]
    tp = np.sum(pred_m * probs * mask_u) + 1e-6
    fp = np.sum(pred_m * (1 - probs) * mask_u) + 1e-6
    fn = np.sum((1 - pred_m) * probs * mask_u) + 1e-6
    return float(2 * tp / (2 * tp + fp - 1e-6 + fn))


# ============================================================================
# Dispatch
# ============================================================================
_models: RibonanzaNet2Models | None = None
_OPERATIONS = ("predict_reactivity", "predict_structure")


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _models
    operation = input_dict["operation"]
    if operation not in _OPERATIONS:
        raise ValueError(f"ribonanzanet2: unknown operation {operation!r}; valid: {list(_OPERATIONS)}")
    if _models is None:
        _models = RibonanzaNet2Models()
    _models.load(operation, input_dict["model_checkpoint"], input_dict["device"])
    if operation == "predict_reactivity":
        return {"profiles": _models.predict_reactivity(input_dict["sequences"])}
    return {
        "structures": _models.predict_structure(
            input_dict["sequences"],
            theta=input_dict["theta"],
            min_len_helix=input_dict["min_len_helix"],
            return_pair_probabilities=input_dict["return_pair_probabilities"],
        )
    }


def to_device(device: str) -> dict[str, Any]:
    """Move the persistent models to ``device``."""
    if _models is not None and _models.models:
        _models.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory for the models' device."""
    device = _models.device if _models is not None else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        request = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(request), handle)
