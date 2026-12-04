"""Local DeepSTABp inference: ProtT5-XL mean embeddings into the DeepSTABp Tm regressor."""

import json
import os
import sys
from typing import Any

from standalone_helpers import (
    StatusCounter,
    get_logger,
    move_model_to_device,
    require_weights_dir,
    serialize_output,
)

logger = get_logger(__name__)

# ProtT5-XL-UniRef50 (full model; only the encoder is loaded). Upstream loads the unpinned main
# branch; this pins the commit main pointed to when the wrapper was written.
PROTT5_REPO = "Rostlab/prot_t5_xl_uniref50"
PROTT5_REVISION = "973be27c52ee6474de9c945952a8008aeb2a1a73"

# Bundled checkpoint names -> file under the toolkit weights dir (downloaded by setup.sh).
_BUNDLED_CHECKPOINTS: dict[str, str] = {"deepstabp": "deepstabp_b25_sampled_10k_tuned_2_d01.ckpt"}

# Min-max scaling constants from upstream predictor.py (determine_tm). The growth-temperature
# constants are the rounded values upstream uses; the Tm constants are its full-precision ones.
_GROWTH_MIN, _GROWTH_MAX = 30.44167, 97.4167
_TM_MIN, _TM_MAX = 30.441673997070385, 97.4166905791789

# Residue codes upstream's FASTA reader rewrites to X before embedding.
_AMBIGUOUS = str.maketrans(dict.fromkeys("OUJZB", "X"))


def _build_mlp() -> Any:
    """Build DeepSTABp's regressor (upstream ``deepSTAPpMLP``) as a plain ``torch.nn.Module``."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class DeepSTABpMLP(nn.Module):  # type: ignore[misc]  # torch is untyped in the orchestrator env
        """Layer names and order match the upstream Lightning module, so its state dict loads as-is."""

        def __init__(self, dropout: float = 0.1) -> None:
            super().__init__()
            self.zero_layer = nn.Linear(1064, 4098)
            self.zero_dropout = nn.Dropout1d(dropout)
            self.first_layer = nn.Linear(4098, 512)
            self.first_dropout = nn.Dropout1d(dropout)
            self.second_layer = nn.Linear(512, 256)
            self.second_dropout = nn.Dropout1d(dropout)
            self.third_layer = nn.Linear(256, 128)
            self.third_dropout = nn.Dropout1d(dropout)
            self.seventh_layer = nn.Linear(128, 1)
            self.species_layer_one = nn.Linear(1, 20)
            self.species_layer_two = nn.Linear(20, 20)
            self.species_dropout = nn.Dropout1d(dropout)
            self.batch_norm0 = nn.LayerNorm(4098)
            self.batch_norm1 = nn.LayerNorm(512)
            self.batch_norm2 = nn.LayerNorm(256)
            self.batch_norm3 = nn.LayerNorm(128)
            self.lysate = nn.Linear(1, 20)
            self.lysate2 = nn.Linear(20, 10)
            self.lysate_dropout = nn.Dropout1d(dropout)
            self.cell = nn.Linear(1, 20)
            self.cell2 = nn.Linear(20, 10)
            self.cell_dropout = nn.Dropout1d(dropout)

        def forward(self, x: Any, species: Any, lysate: Any, cell: Any) -> Any:
            x = x.float()
            species = species.float().reshape(-1, 1)
            lysate = lysate.float().reshape(-1, 1)
            cell = cell.float().reshape(-1, 1)
            lysate = self.lysate_dropout(F.selu(self.lysate(lysate)))
            lysate = self.lysate_dropout(F.selu(self.lysate2(lysate)))
            cell = self.cell_dropout(F.selu(self.cell(cell)))
            cell = self.cell_dropout(F.selu(self.cell2(cell)))
            species = self.species_dropout(F.selu(self.species_layer_one(species)))
            species = self.species_dropout(F.selu(self.species_layer_two(species)))
            x = torch.cat([lysate, cell, x, species], dim=1)
            x = self.zero_dropout(self.batch_norm0(F.selu(self.zero_layer(x))))
            x = self.first_dropout(self.batch_norm1(F.selu(self.first_layer(x))))
            x = self.second_dropout(self.batch_norm2(F.selu(self.second_layer(x))))
            x = self.third_dropout(self.batch_norm3(F.selu(self.third_layer(x))))
            return self.seventh_layer(x)

    return DeepSTABpMLP()


def _resolve_checkpoint(model_checkpoint: str) -> str:
    """Map a bundled name to its cached file, or treat anything else as a user path."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        path = os.path.join(require_weights_dir("deepstabp"), _BUNDLED_CHECKPOINTS[model_checkpoint])
        if not os.path.isfile(path):
            raise FileNotFoundError(f"deepstabp: bundled checkpoint missing at {path}; rerun the env setup")
        return path
    if not os.path.isfile(model_checkpoint):
        raise FileNotFoundError(
            f"deepstabp: model_checkpoint {model_checkpoint!r} is neither a bundled name "
            f"({', '.join(sorted(_BUNDLED_CHECKPOINTS))}) nor an existing file"
        )
    return model_checkpoint


class DeepSTABpModel:
    """ProtT5-XL encoder plus the DeepSTABp regressor, loaded lazily."""

    def __init__(self) -> None:
        """Start unloaded; ``load()`` fetches the models on first use."""
        self._loaded = False
        self.device: str | None = None
        self.model_checkpoint: str | None = None
        self.tokenizer: Any = None
        self.encoder: Any = None
        self.mlp: Any = None

    def load(self, model_checkpoint: str, device: str) -> None:
        """Load ProtT5 (once) and the requested regressor checkpoint onto ``device``."""
        import torch
        from transformers import T5EncoderModel, T5Tokenizer

        if self.encoder is None:
            logger.update_status("Loading ProtT5-XL encoder")
            self.tokenizer = T5Tokenizer.from_pretrained(PROTT5_REPO, revision=PROTT5_REVISION, do_lower_case=False)
            self.encoder = T5EncoderModel.from_pretrained(PROTT5_REPO, revision=PROTT5_REVISION).eval()
        if self.model_checkpoint != model_checkpoint:
            logger.update_status("Loading DeepSTABp checkpoint")
            state = torch.load(_resolve_checkpoint(model_checkpoint), map_location="cpu", weights_only=True)
            mlp = _build_mlp()
            mlp.load_state_dict(state["state_dict"])
            self.mlp = mlp.eval()
            self.model_checkpoint = model_checkpoint
            self.device = None
        if self.device != device:
            self.encoder = move_model_to_device(self.encoder, self.device or "cpu", device)
            self.mlp = move_model_to_device(self.mlp, self.device or "cpu", device)
            self.device = device
        self._loaded = True

    def to_device(self, device: str) -> None:
        """Move both networks to ``device``."""
        if not self._loaded:
            return
        self.encoder = move_model_to_device(self.encoder, self.device or "cpu", device)
        self.mlp = move_model_to_device(self.mlp, self.device or "cpu", device)
        self.device = device

    def embed(self, sequences: list[str], batch_size: int) -> Any:
        """Mean ProtT5 embedding per sequence over residue positions (the final ``</s>`` excluded)."""
        import torch

        batches = [sequences[i : i + batch_size] for i in range(0, len(sequences), batch_size)]
        means = []
        for batch in StatusCounter(logger, "Embedding batch %d/%d", batches, total=len(batches)):
            spaced = [" ".join(seq.translate(_AMBIGUOUS)) for seq in batch]
            ids = self.tokenizer.batch_encode_plus(spaced, add_special_tokens=True, padding=True)
            input_ids = torch.tensor(ids["input_ids"], device=self.device)
            attention_mask = torch.tensor(ids["attention_mask"], device=self.device)
            with torch.inference_mode():
                hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            for row in range(hidden.shape[0]):
                seq_len = int(attention_mask[row].sum().item())
                means.append(hidden[row, : seq_len - 1].float().mean(dim=0))
        return torch.stack(means)

    def predict(
        self, sequences: list[str], growth_temperature: float, measurement_condition: str, batch_size: int
    ) -> list[float]:
        """Predict a melting temperature (°C) per sequence."""
        import torch

        embedding = self.embed(sequences, batch_size)
        n = embedding.shape[0]
        species = torch.full((n,), (growth_temperature - _GROWTH_MIN) / (_GROWTH_MAX - _GROWTH_MIN), device=self.device)
        is_lysate = 1.0 if measurement_condition == "lysate" else 0.0
        lysate = torch.full((n,), is_lysate, device=self.device)
        cell = torch.full((n,), 1.0 - is_lysate, device=self.device)
        with torch.inference_mode():
            scaled = self.mlp(embedding, species, lysate, cell).flatten()
        return (scaled * (_TM_MAX - _TM_MIN) + _TM_MIN).cpu().tolist()  # type: ignore[no-any-return]


_model = DeepSTABpModel()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    if operation != "predict":
        raise ValueError(f"deepstabp: unknown operation {operation!r}")
    condition = input_dict["measurement_condition"]
    if condition not in ("lysate", "cell"):
        raise ValueError(f"deepstabp: measurement_condition must be 'lysate' or 'cell', got {condition!r}")
    _model.load(input_dict["model_checkpoint"], input_dict["device"])
    tms = _model.predict(
        sequences=input_dict["sequences"],
        growth_temperature=float(input_dict["growth_temperature"]),
        measurement_condition=condition,
        batch_size=max(1, int(input_dict.get("batch_size", 1))),
    )
    return {"melting_temperatures": tms}


def to_device(device: str) -> dict[str, Any]:
    """Move the loaded models to the specified device."""
    if not _model._loaded:
        return {"success": True, "device": device, "note": "model not loaded yet"}
    _model.to_device(device)
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage."""
    from standalone_helpers import get_pytorch_memory_stats

    return get_pytorch_memory_stats(_model.device or 0)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("deepstabp: usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
