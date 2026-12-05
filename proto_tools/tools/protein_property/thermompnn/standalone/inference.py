"""Local ThermoMPNN inference: site-saturation ΔΔG for one chain of a PDB file."""

import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from standalone_helpers import (
    AMINO_ACIDS_LIST,
    get_logger,
    move_model_to_device,
    require_weights_dir,
    serialize_output,
)

logger = get_logger(__name__)

# Upstream source files (transfer_model.py, protein_mpnn_utils.py, model_utils.py) fetched by setup.sh.
_SRC_DIR = Path(sys.prefix) / "thermompnn_src"

# Bundled checkpoint names -> file under the toolkit weights dir (downloaded by setup.sh).
_BUNDLED_CHECKPOINTS: dict[str, str] = {"thermompnn": "thermoMPNN_default.pt"}

# Model settings from upstream analysis/custom_inference.py; the frozen ProteinMPNN encoder is
# read from {thermompnn_dir}/vanilla_model_weights/v_48_020.pt.
_MODEL_CONFIG: dict[str, Any] = {
    "training": {"num_workers": 8, "learn_rate": 0.001, "epochs": 100, "lr_schedule": True},
    "model": {
        "hidden_dims": [64, 32],
        "subtract_mut": True,
        "num_final_layers": 2,
        "freeze_weights": True,
        "load_pretrained": True,
        "lightattn": True,
        "lr_schedule": True,
    },
}

# Substitutions scored at each position, in proto's canonical order (upstream SSM order).
_AMINO_ACIDS = "".join(AMINO_ACIDS_LIST)


@dataclass
class _Mutation:
    """The fields of upstream ``datasets.Mutation`` that ``TransferModel.forward`` reads."""

    position: int
    wildtype: str
    mutation: str


def _resolve_checkpoint(model_checkpoint: str) -> str:
    """Map a bundled name to its cached file, or treat anything else as a user path."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        path = os.path.join(require_weights_dir("thermompnn"), _BUNDLED_CHECKPOINTS[model_checkpoint])
        if not os.path.isfile(path):
            raise FileNotFoundError(f"thermompnn: bundled checkpoint missing at {path}; rerun the env setup")
        return path
    if not os.path.isfile(model_checkpoint):
        raise FileNotFoundError(
            f"thermompnn: model_checkpoint {model_checkpoint!r} is neither a bundled name "
            f"({', '.join(sorted(_BUNDLED_CHECKPOINTS))}) nor an existing file"
        )
    return model_checkpoint


def parser_residue_keys(pdb_path: str, chain: str) -> list[str | None]:
    """Author residue label for each slot of upstream ``alt_parse_PDB``'s sequence.

    Mirrors the residue loop of ``alt_parse_PDB_biounits``: residue numbers from the lowest to the
    highest in the chain, one slot per insertion code (sorted), and ``None`` for a missing number,
    which upstream fills with a gap.
    """
    residues: dict[int, set[str]] = {}
    with open(pdb_path, "rb") as handle:
        for raw in handle:
            line = raw.decode("utf-8", "ignore").rstrip()
            if line[:6] == "HETATM" and line[17:20] == "MSE":
                line = "ATOM  " + line[6:]
            if line[:4] != "ATOM" or line[21:22] != chain:
                continue
            resn = line[22:27].strip()
            icode, number = (resn[-1], int(resn[:-1])) if resn[-1].isalpha() else ("", int(resn))
            residues.setdefault(number, set()).add(icode)
    if not residues:
        raise ValueError(f"thermompnn: no ATOM records for chain {chain!r}")
    keys: list[str | None] = []
    for number in range(min(residues), max(residues) + 1):
        if number in residues:
            keys.extend(f"{number}{icode}" for icode in sorted(residues[number]))
        else:
            keys.append(None)
    return keys


class ThermoMPNNModel:
    """ThermoMPNN transfer model, loaded lazily."""

    def __init__(self) -> None:
        """Start unloaded; ``load()`` builds the model on first use."""
        self._loaded = False
        self.device: str | None = None
        self.model_checkpoint: str | None = None
        self.model: Any = None

    def load(self, model_checkpoint: str, device: str) -> None:
        """Build ThermoMPNN, load ``model_checkpoint``, and move it to ``device``."""
        import torch
        from omegaconf import OmegaConf  # type: ignore[import-not-found]

        if str(_SRC_DIR) not in sys.path:
            sys.path.insert(0, str(_SRC_DIR))
        from transfer_model import TransferModel  # type: ignore[import-not-found]

        if self.model_checkpoint != model_checkpoint:
            logger.update_status("Loading ThermoMPNN checkpoint")
            cfg = OmegaConf.create(_MODEL_CONFIG)
            cfg.platform = {"thermompnn_dir": require_weights_dir("thermompnn")}
            model = TransferModel(cfg)
            # Lightning checkpoint (upstream TransferModelPL); its hyper_parameters hold an OmegaConf object.
            state = torch.load(_resolve_checkpoint(model_checkpoint), map_location="cpu", weights_only=False)
            model_state = {k[len("model.") :]: v for k, v in state["state_dict"].items() if k.startswith("model.")}
            model.load_state_dict(model_state)
            self.model = model.eval()
            self.model_checkpoint = model_checkpoint
            self.device = None
        if self.device != device:
            self.model = move_model_to_device(self.model, self.device or "cpu", device)
            self.device = device
        self._loaded = True

    def to_device(self, device: str) -> None:
        """Move the model to ``device``."""
        if not self._loaded:
            return
        self.model = move_model_to_device(self.model, self.device or "cpu", device)
        self.device = device

    def ddg(self, pdb_path: str, chain_id: str) -> dict[str, Any]:
        """Predict ΔΔG for all 19 substitutions at every resolved position of ``chain_id``."""
        import torch
        from protein_mpnn_utils import alt_parse_PDB  # type: ignore[import-not-found]

        pdb = alt_parse_PDB(pdb_path, chain_id)
        parsed_seq = pdb[0]["seq"]
        keys = parser_residue_keys(pdb_path, chain_id)
        if len(keys) != len(parsed_seq):
            raise ValueError(f"thermompnn: parsed {len(parsed_seq)} residues but numbered {len(keys)}")

        mutations: list[_Mutation] = []
        labels: list[tuple[str, int]] = []
        sequence = []
        for slot, wildtype in enumerate(parsed_seq):
            key = keys[slot]
            if wildtype == "-" or key is None:  # missing or non-standard residue: upstream skips it
                continue
            sequence.append(wildtype)
            for mutant in _AMINO_ACIDS:
                if mutant != wildtype:
                    mutations.append(_Mutation(position=slot, wildtype=wildtype, mutation=mutant))
                    labels.append((key, len(sequence)))
        if not mutations:
            raise ValueError(f"thermompnn: chain {chain_id!r} has no standard residues with backbone atoms")

        logger.update_status("Scoring single mutants", level=logging.DEBUG)
        with torch.no_grad():
            predictions, _ = self.model(pdb, mutations)
        rows = [
            {
                "mutation": f"{mut.wildtype}{key}{mut.mutation}",
                "residue_number": key,
                "sequence_index": index,
                "wildtype": mut.wildtype,
                "mutant": mut.mutation,
                "ddg": float(pred["ddG"].item()),
            }
            for mut, (key, index), pred in zip(mutations, labels, predictions, strict=True)
        ]
        return {"sequence": "".join(sequence), "mutations": rows}


_model = ThermoMPNNModel()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    if operation != "ddg":
        raise ValueError(f"thermompnn: unknown operation {operation!r}")
    _model.load(input_dict["model_checkpoint"], input_dict["device"])
    return _model.ddg(input_dict["pdb_path"], input_dict["chain_id"])


def to_device(device: str) -> dict[str, Any]:
    """Move the loaded model to the specified device."""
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
        raise ValueError("thermompnn: usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
