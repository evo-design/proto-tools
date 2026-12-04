"""TemStaPro standalone inference: ProtT5-XL mean embeddings scored by threshold classifiers.

Follows upstream TemStaPro's mean-embedding mode (``temstapro`` script, ``prottrans_models.py``,
``model_flow.py`` and ``results.py`` at the commit pinned in ``setup.sh``). The classifier weights
are read from the upstream checkout that ``setup.sh`` places in the toolkit's weights folder.
"""

import json
import os
import sys
from typing import Any

from standalone_helpers import (
    StatusCounter,
    get_logger,
    get_pytorch_memory_stats,
    move_model_to_device,
    resolve_weights_dir,
    serialize_output,
)

logger = get_logger(__name__)

PT_MODEL = "Rostlab/prot_t5_xl_half_uniref50-enc"
SEEDS = ["1", "2", "3", "4", "5"]
INPUT_SIZE = 1024
HIDDEN_LAYER_SIZES = (256, 128)
TEMPERATURE_THRESHOLDS_ALL = [40, 45, 50, 55, 60, 65, 70, 75, 80]

# Upstream get_embeddings batching: cumulative residues per batch, the length above which a
# sequence is embedded on its own, and the sequence cap per batch.
MAX_RESIDUES = 4000
MAX_SEQ_LEN = 2000
MAX_BATCH = 100

TEMPERATURE_RANGES = {
    6: ["<40", "[40-45)", "[45-50)", "[50-55)", "[55-60)", "[60-65)", "65<="],
    9: ["<40", "[40-45)", "[45-50)", "[50-55)", "[55-60)", "[60-65)", "[65-70)", "[70-75)", "[75-80)", "80<="],
}
THERMOPHILICITY_LABELS = {
    "mesophilic": ["<40", "[40-45)", "<45"],
    "thermophilic": ["[45-50)", "[50-55)", "[55-60)", "[60-65)", "65<=", "[65-70)", "[70-75)", "<75"],
    "hyperthermophilic": ["[75-80)", "80<="],
}


def _repo_dir() -> str:
    """Path to the upstream TemStaPro checkout made by setup.sh."""
    weights_dir = resolve_weights_dir("temstapro")
    if weights_dir is None:
        raise RuntimeError("temstapro: could not resolve the weights directory; re-run setup.sh")
    repo_dir = os.path.join(weights_dir, "TemStaPro")
    if not os.path.isdir(os.path.join(repo_dir, "models")):
        raise RuntimeError(f"temstapro: classifier checkout not found at {repo_dir!r}; re-run setup.sh")
    return repo_dir


def _build_classifier(torch: Any) -> Any:
    """Upstream ``MLP_C2H2``: 1024 -> 256 -> 128 -> 1 with ReLU and a sigmoid output.

    The layers sit in a ``model`` ModuleList, so upstream checkpoints load with the
    ``model.model.`` -> ``model.`` key rename that upstream applies.
    """
    nn = torch.nn
    classifier = nn.Module()
    classifier.model = nn.ModuleList(
        [
            nn.Linear(INPUT_SIZE, HIDDEN_LAYER_SIZES[0]),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYER_SIZES[0], HIDDEN_LAYER_SIZES[1]),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYER_SIZES[1], 1),
            nn.Sigmoid(),
        ]
    )
    return classifier


def _classify(classifier: Any, embeddings: Any) -> Any:
    """Apply a classifier's layers in order (upstream ``MLP_C2H2.forward``)."""
    point = embeddings
    for layer in classifier.model:
        point = layer(point)
    return point


def temperature_label(predictions: list[float], ranges: list[str], left_hand: bool) -> str:
    """Upstream ``results.get_temperature_label``."""
    n = len(predictions)
    if left_hand:
        for j, pred in enumerate(predictions):
            if pred < 0.5:
                return ranges[j]
            if j != n - 1:
                continue
            return ranges[-1]
    else:
        for j, pred in enumerate(predictions[::-1]):
            if pred >= 0.5:
                return ranges[n - j]
            if j != n - 1:
                continue
            return ranges[0]
    raise ValueError("temstapro: no predictions to label")


def detect_clash(predictions: list[float]) -> bool:
    """Upstream ``results.detect_clash`` with ``left_hand=True``: a rounded prediction rises."""
    rounded = [round(p) for p in predictions]
    return any(rounded[j - 1] < rounded[j] for j in range(1, len(rounded)))


def thermophilicity(left: str, right: str) -> str:
    """Upstream thermophilicity column: set only when both labels agree."""
    if left == right:
        for label, ranges in THERMOPHILICITY_LABELS.items():
            if left in ranges:
                return label
    return "undetermined"


class TemStaProModel:
    """Lazy-loaded ProtT5-XL encoder plus the threshold classifier ensemble."""

    def __init__(self) -> None:
        """Initialize empty model slots."""
        self._loaded = False
        self.device = "cpu"
        self.encoder: Any = None
        self.tokenizer: Any = None
        self.classifiers: dict[tuple[int, str], Any] = {}

    def load(self, device: str) -> None:
        """Load the encoder and every classifier onto ``device``."""
        if self._loaded:
            if device != self.device:
                self.to_device(device)
            return
        import torch
        from transformers import T5EncoderModel, T5Tokenizer

        logger.update_status("Loading ProtT5-XL encoder")
        # Upstream loads with the default dtype (float32), not the checkpoint's half precision.
        self.tokenizer = T5Tokenizer.from_pretrained(PT_MODEL, do_lower_case=False)
        self.encoder = T5EncoderModel.from_pretrained(PT_MODEL).to(device).eval()

        logger.update_status("Loading TemStaPro classifiers")
        models_dir = os.path.join(_repo_dir(), "models")
        for threshold in TEMPERATURE_THRESHOLDS_ALL:
            for seed in SEEDS:
                path = os.path.join(models_dir, f"mean_major_imbal-{threshold}_s{seed}.pt")
                state_dict = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
                state_dict = {key.replace("model.model.", "model."): value for key, value in state_dict.items()}
                classifier = _build_classifier(torch)
                classifier.load_state_dict(state_dict)
                self.classifiers[(threshold, seed)] = classifier.to(device).eval()
        self.device = device
        self._loaded = True

    def to_device(self, device: str) -> None:
        """Move the encoder and classifiers to ``device``."""
        if self.encoder is not None:
            self.encoder = move_model_to_device(self.encoder, self.device, device)
            for key, classifier in self.classifiers.items():
                self.classifiers[key] = classifier.to(device)
        self.device = device

    def embed(self, sequences: list[str]) -> list[Any]:
        """Mean ProtT5 embedding per sequence, batched as upstream ``get_embeddings`` does."""
        import torch

        # Upstream process_FASTA maps the rare residues U, Z and O to X.
        cleaned = [s.replace("U", "X").replace("Z", "X").replace("O", "X") for s in sequences]
        order = sorted(range(len(cleaned)), key=lambda i: len(cleaned[i]), reverse=True)
        means: list[Any] = [None] * len(cleaned)
        batch: list[int] = []
        counter = StatusCounter(logger, "Embedding sequence %d/%d", total=len(order))
        for done, index in enumerate(order, start=1):
            seq_len = len(cleaned[index])
            batch.append(index)
            n_res_batch = sum(len(cleaned[i]) for i in batch) + seq_len
            if len(batch) >= MAX_BATCH or n_res_batch >= MAX_RESIDUES or done == len(order) or seq_len > MAX_SEQ_LEN:
                encoding = self.tokenizer(
                    [" ".join(cleaned[i]) for i in batch], add_special_tokens=True, padding="longest"
                )
                input_ids = torch.tensor(encoding["input_ids"]).to(self.device)
                attention_mask = torch.tensor(encoding["attention_mask"]).to(self.device)
                with torch.no_grad():
                    hidden = self.encoder(input_ids, attention_mask=attention_mask).last_hidden_state
                for row, i in enumerate(batch):
                    # Residue positions only; the trailing </s> token is excluded.
                    means[i] = hidden[row, : len(cleaned[i])].mean(dim=0).float()
                batch = []
                counter(done)
        return means

    def predict(self, sequences: list[str], thresholds: list[int]) -> list[dict[str, Any]]:
        """Ensemble-mean probability per threshold, plus upstream's labels and clash flag."""
        import torch

        embeddings = torch.stack(self.embed(sequences))
        probabilities = torch.zeros(len(sequences), len(thresholds), device=embeddings.device)
        with torch.no_grad():
            for column, threshold in enumerate(thresholds):
                for seed in SEEDS:
                    probabilities[:, column] += _classify(self.classifiers[(threshold, seed)], embeddings)[:, 0]
        probabilities /= len(SEEDS)

        ranges = TEMPERATURE_RANGES[len(thresholds)]
        more_thresholds = len(thresholds) == len(TEMPERATURE_THRESHOLDS_ALL)
        records = []
        for row in probabilities.cpu().tolist():
            left = temperature_label(row, ranges, left_hand=True)
            right = temperature_label(row, ranges, left_hand=False)
            records.append(
                {
                    "probabilities": row,
                    "left_hand_label": left,
                    "right_hand_label": right,
                    "clash": detect_clash(row),
                    "thermophilicity": thermophilicity(left, right) if more_thresholds else None,
                }
            )
        return records


_model: TemStaProModel | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    operation = input_dict["operation"]
    if operation != "predict":
        raise ValueError(f"temstapro: unknown operation {operation!r}; valid: ['predict']")
    thresholds = [int(t) for t in input_dict["thresholds"]]
    if len(thresholds) not in TEMPERATURE_RANGES or any(t not in TEMPERATURE_THRESHOLDS_ALL for t in thresholds):
        raise ValueError(f"temstapro: unsupported thresholds {thresholds}")
    if _model is None:
        _model = TemStaProModel()
    _model.load(input_dict["device"])
    return {"predictions": _model.predict(input_dict["sequences"], thresholds)}


def to_device(device: str) -> dict[str, Any]:
    """Move the loaded models to a specified device (called by DeviceManager)."""
    global _model
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage (called by DeviceManager for monitoring)."""
    global _model
    device = _model.device if _model is not None else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("temstapro: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
