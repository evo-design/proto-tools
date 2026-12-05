"""Local SPURS inference: site-saturation ΔΔG for one chain of a PDB file."""

import json
import os
import sys
from typing import Any

from standalone_helpers import (
    AMINO_ACIDS_LIST,
    get_logger,
    move_model_to_device,
    require_weights_dir,
    serialize_output,
)

logger = get_logger(__name__)

# Bundled checkpoint names -> run directory under the toolkit weights dir (downloaded by setup.sh),
# laid out as upstream's get_SPURS expects: .hydra/config.yaml and checkpoints/best.ckpt.
_BUNDLED_CHECKPOINTS: dict[str, str] = {"spurs": "spurs"}

# Column order of SPURS's per-position ΔΔG matrix (upstream spurs.models.stability.spurs), which is
# proto's canonical order.
_AMINO_ACIDS = "".join(AMINO_ACIDS_LIST)


def _resolve_checkpoint(model_checkpoint: str) -> str:
    """Map a bundled name to its cached run directory, or treat anything else as a user path."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        path = os.path.join(require_weights_dir("spurs"), _BUNDLED_CHECKPOINTS[model_checkpoint])
    elif os.path.isdir(model_checkpoint):
        path = model_checkpoint
    else:
        raise FileNotFoundError(
            f"spurs: model_checkpoint {model_checkpoint!r} is neither a bundled name "
            f"({', '.join(sorted(_BUNDLED_CHECKPOINTS))}) nor an existing directory"
        )
    for name in (".hydra/config.yaml", "checkpoints/best.ckpt"):
        if not os.path.isfile(os.path.join(path, name)):
            raise FileNotFoundError(f"spurs: {name} missing under {path}; rerun the env setup or fix the path")
    return path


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
        raise ValueError(f"spurs: no ATOM records for chain {chain!r}")
    keys: list[str | None] = []
    for number in range(min(residues), max(residues) + 1):
        if number in residues:
            keys.extend(f"{number}{icode}" for icode in sorted(residues[number]))
        else:
            keys.append(None)
    return keys


class SPURSModel:
    """SPURS single-mutant model, loaded lazily."""

    def __init__(self) -> None:
        """Start unloaded; ``load()`` builds the model on first use."""
        self._loaded = False
        self.device: str | None = None
        self.model_checkpoint: str | None = None
        self.model: Any = None
        self.cfg: Any = None

    def load(self, model_checkpoint: str, device: str) -> None:
        """Build SPURS from ``model_checkpoint`` (ESM2-650M comes from torch hub) and move it to ``device``."""
        import torch
        from omegaconf import OmegaConf  # type: ignore[import-not-found]
        from spurs.inference import _seed_everything  # type: ignore[import-not-found]
        from spurs.models.stability.spurs import SPURS  # type: ignore[import-not-found]

        if self.model_checkpoint != model_checkpoint:
            logger.update_status("Loading SPURS checkpoint")
            # Upstream spurs.inference.get_SPURS, except that torch.load passes weights_only=False:
            # torch >= 2.6 defaults to True, which rejects the OmegaConf objects in this Lightning
            # checkpoint. The bundled checkpoint is pinned by SHA-256 in setup.sh.
            run_dir = _resolve_checkpoint(model_checkpoint)
            cfg = OmegaConf.load(os.path.join(run_dir, ".hydra/config.yaml"))
            del cfg["model"]["_target_"]
            _seed_everything(cfg["train"]["seed"])
            model = SPURS(cfg["model"])
            state = torch.load(os.path.join(run_dir, "checkpoints/best.ckpt"), map_location="cpu", weights_only=False)
            model.load_state_dict({k[6:]: v for k, v in state["state_dict"].items() if "model." in k}, strict=False)
            self.model = model.eval()
            self.cfg = cfg
            self.model_checkpoint = model_checkpoint
            self.device = "cpu"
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
        """Predict ΔΔG for all 19 substitutions at every position of ``chain_id``."""
        import torch
        from spurs.datamodules.datasets.utils import alt_parse_PDB  # type: ignore[import-not-found]
        from spurs.inference import parse_pdb

        parsed_seq = alt_parse_PDB(pdb_path, chain_id)[0]["seq"]
        keys = parser_residue_keys(pdb_path, chain_id)
        if len(keys) != len(parsed_seq):
            raise ValueError(f"spurs: parsed {len(parsed_seq)} residues but numbered {len(keys)}")
        missing = [keys[i] or f"slot {i + 1}" for i, aa in enumerate(parsed_seq) if aa == "-" or keys[i] is None]
        if missing:
            raise ValueError(
                f"spurs: chain {chain_id!r} has missing or non-standard residues ({', '.join(missing[:5])}"
                f"{', ...' if len(missing) > 5 else ''}); SPURS needs a complete chain, e.g. a predicted structure"
            )

        pdb = parse_pdb(pdb_path, "input", chain_id, self.cfg, device=self.device)
        sequence = pdb["seq"]
        if sequence != parsed_seq:
            raise ValueError("spurs: featurized sequence differs from the parsed chain sequence")
        logger.update_status("Scoring single mutants")
        with torch.no_grad():
            matrix = self.model(pdb, return_logist=True).float().cpu().tolist()

        rows = []
        for index, (wildtype, key) in enumerate(zip(sequence, keys, strict=True), start=1):
            for column, mutant in enumerate(_AMINO_ACIDS):
                if mutant == wildtype:
                    continue
                rows.append(
                    {
                        "mutation": f"{wildtype}{key}{mutant}",
                        "residue_number": key,
                        "sequence_index": index,
                        "wildtype": wildtype,
                        "mutant": mutant,
                        "ddg": float(matrix[index - 1][column]),
                    }
                )
        return {"sequence": sequence, "mutations": rows}


_model = SPURSModel()


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    operation = input_dict["operation"]
    if operation != "ddg":
        raise ValueError(f"spurs: unknown operation {operation!r}")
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
        raise ValueError("spurs: usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(serialize_output(result), f)
