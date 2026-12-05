"""CRISPRon inference: CRISPRoff binding energies plus the six-model CRISPRon ensemble.

CRISPRon (Xiang et al. 2021) takes a one-hot 30-nt context and the gRNA-target
binding energy delta G_B, which is the ``CRISPRoff_score`` of the CRISPRoff 1.1.2
pipeline (Alkan et al. 2018). The energy comes from CRISPRoff's own code, loaded
from the weights directory, with its RNAfold subprocess call replaced by the
ViennaRNA Python bindings and rounded to the two decimals RNAfold prints. The
networks are the published Keras SavedModels, averaged as ``DeepCRISPRon_eval.py``
does.

Usage (called by ToolInstance, not directly):
    python inference.py <input.json> <output.json>
"""

import importlib.util
import json
import os
import sys
from types import ModuleType
from typing import Any

from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)

CRISPRON_MODELS = "crispron_repo/data/deep_models/best"
CRISPROFF_DIR = "crisproff-1.1.2"
_BASES = "ACGT"


def _load_crisproff(weights_dir: str) -> ModuleType:
    """Import CRISPRoff's pipeline module and load its duplex energy parameters."""
    import RNA

    root = os.path.join(weights_dir, CRISPROFF_DIR)
    spec = importlib.util.spec_from_file_location(
        "crisproff_pipeline", os.path.join(root, "CRISPRspec_CRISPRoff_pipeline.py")
    )
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"crispron: CRISPRoff pipeline missing under {root}; rebuild the env")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.read_energy_parameters(os.path.join(root, "energy_dics.pkl"))

    folds: dict[str, float] = {}

    def rnafold_energy(seq: str) -> float:
        """MFE of the spacer as RNAfold prints it (two decimals), cached like upstream."""
        if seq not in folds:
            _, mfe = RNA.fold(seq.upper().replace("T", "U"))
            folds[seq] = float(f"{mfe:.2f}")
        return folds[seq]

    setattr(module, "get_rnafold_eng", rnafold_energy)  # noqa: B010 - replace the RNAfold subprocess call
    return module


class CRISPRon:
    """CRISPRoff energy model plus the CRISPRon network ensemble, loaded once."""

    def __init__(self) -> None:
        """Defer loading until the first request."""
        self._loaded = False
        self.crisproff: Any = None
        self.models: list[Any] = []

    def load(self) -> None:
        """Load the CRISPRoff energy parameters and the six CRISPRon SavedModels."""
        if self._loaded:
            return
        from tensorflow.keras import models

        weights_dir = require_weights_dir("crispron")
        logger.update_status("Loading CRISPRon models")
        self.crisproff = _load_crisproff(weights_dir)
        model_root = os.path.join(weights_dir, CRISPRON_MODELS)
        model_dirs = sorted(d for d in os.listdir(model_root) if d.endswith(".model.best"))
        if len(model_dirs) != 6:
            raise FileNotFoundError(f"crispron: expected 6 models under {model_root}, found {model_dirs}")
        self.models = [models.load_model(os.path.join(model_root, d), compile=False) for d in model_dirs]
        self._loaded = True

    def binding_energies(self, contexts: list[str]) -> list[float]:
        """CRISPRoff ``CRISPRoff_score`` of each context's 23-nt protospacer + PAM."""
        guides = {str(i): context[4:27] for i, context in enumerate(contexts)}
        _, features = self.crisproff.get_energy_features_for_guides(guides)
        return [float(features[str(i)]["CRISPRoff_score"]) for i in range(len(contexts))]

    def predict(self, contexts: list[str]) -> tuple[list[float], list[float]]:
        """Return (ensemble mean score, delta G_B) for each 30-nt context."""
        import numpy as np

        self.load()
        energies = self.binding_energies(contexts)
        x = np.zeros((len(contexts), 30, 4), dtype=np.float32)
        for i, context in enumerate(contexts):
            for j, base in enumerate(context):
                x[i, j, _BASES.index(base)] = 1.0
        g = np.asarray(energies, dtype=np.float32)
        outputs = [np.asarray(model.predict([x, g], verbose=0), dtype=np.float64)[:, 0] for model in self.models]
        scores = np.mean(np.stack(outputs), axis=0)
        return [float(s) for s in scores], energies


_model: CRISPRon | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Score the request's 30-nt contexts with CRISPRon.

    Args:
        input_dict: Request with ``sequences`` (validated 30-nt NGG contexts).

    Returns:
        Dict with ``scores`` and ``binding_energies``, one per context in input order.
    """
    global _model
    if _model is None:
        _model = CRISPRon()
    scores, energies = _model.predict(input_dict["sequences"])
    return {"scores": scores, "binding_energies": energies}


def to_device(device: str) -> dict[str, Any]:
    """CRISPRon runs on CPU only, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CPU model"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"crispron: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
