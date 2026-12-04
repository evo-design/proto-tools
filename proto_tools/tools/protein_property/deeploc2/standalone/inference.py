"""DeepLoc 2.1 standalone inference on the user-staged DeepLoc2 package."""

import argparse
import csv
import glob
import json
import os
import sys
import tempfile
from typing import Any

from standalone_helpers import get_logger, move_model_to_device, serialize_output

logger = get_logger(__name__)

# Column groups of the results CSV that DeepLoc's ``main`` writes. Names are DeepLoc's own.
_LOCALIZATIONS = [
    "Cytoplasm",
    "Nucleus",
    "Extracellular",
    "Cell membrane",
    "Mitochondrion",
    "Plastid",
    "Endoplasmic reticulum",
    "Lysosome/Vacuole",
    "Golgi apparatus",
    "Peroxisome",
]
_MEMBRANE_TYPES = ["Peripheral", "Transmembrane", "Lipid anchor", "Soluble"]

# DeepLoc keys its output on the FASTA identifier, so synthetic indexed ids are written and mapped
# back by position. User headers could collide or carry characters that break the unquoted CSV.
_ID_PREFIX = "seq"

# The embedding-plus-ensemble class DeepLoc's run_model_* functions construct, per ``-m`` model.
_MODEL_CLASSES = {"Fast": "ESM1bE2E", "Accurate": "ProtT5E2E"}


def _split_labels(field: str) -> list[str]:
    """Split one of DeepLoc's ``|``-joined label columns, mapping an empty cell to no labels."""
    return [label for label in field.split("|") if label]


def parse_results(path: str, num_sequences: int) -> list[dict[str, Any]]:
    """Parse DeepLoc's results CSV into one record per input, in input order.

    Args:
        path (str): The ``results_<timestamp>.csv`` file DeepLoc wrote.
        num_sequences (int): Number of sequences written to the FASTA as ``seq0`` ... ``seq{n-1}``.

    Returns:
        list[dict[str, Any]]: Records with localizations, signals, membrane types and probabilities.

    Raises:
        ValueError: If the header is not DeepLoc 2.1's, or a sequence has no row.
    """
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        expected = ["Protein_ID", "Localizations", "Signals", "Membrane types", *_LOCALIZATIONS, *_MEMBRANE_TYPES]
        if header != expected:
            raise ValueError(f"Unexpected DeepLoc results header {header}; expected {expected}")
        by_id: dict[str, dict[str, Any]] = {}
        for row in reader:
            loc_values = row[4 : 4 + len(_LOCALIZATIONS)]
            mem_values = row[4 + len(_LOCALIZATIONS) :]
            by_id[row[0]] = {
                "localizations": _split_labels(row[1]),
                "signals": _split_labels(row[2]),
                "membrane_types": _split_labels(row[3]),
                "localization_probabilities": dict(zip(_LOCALIZATIONS, map(float, loc_values), strict=True)),
                "membrane_type_probabilities": dict(zip(_MEMBRANE_TYPES, map(float, mem_values), strict=True)),
            }
    missing = [index for index in range(num_sequences) if f"{_ID_PREFIX}{index}" not in by_id]
    if missing:
        raise ValueError(f"DeepLoc returned no row for input indices {missing}")
    return [by_id[f"{_ID_PREFIX}{index}"] for index in range(num_sequences)]


class DeepLoc2Model:
    """DeepLoc 2.1 embedding model and classifier ensembles, loaded once per model choice and device."""

    def __init__(self) -> None:
        """Start unloaded; ``load`` runs on the first prediction."""
        self._loaded = False
        self.model: Any = None
        self.model_name: str | None = None
        self.device: str | None = None

    def load(self, model_name: str, device: str) -> None:
        """Build DeepLoc's end-to-end module for ``model_name`` and move it to ``device``."""
        import DeepLoc2.model as deeploc_model

        logger.update_status(f"Loading DeepLoc 2.1 {model_name} model")
        self.model = getattr(deeploc_model, _MODEL_CLASSES[model_name])().to(device).eval()
        self.model_name = model_name
        self.device = device
        self._loaded = True

    def to_device(self, device: str) -> None:
        """Move the loaded model to ``device``, freeing GPU memory when it leaves CUDA."""
        if not self._loaded:
            raise ValueError("deeploc2: cannot move unloaded model to device; call load() first")
        if device == self.device:
            return
        self.model = move_model_to_device(self.model, self.device, device)
        self.device = device

    def predict(self, sequences: list[str], model_name: str, device: str) -> dict[str, Any]:
        """Run DeepLoc's own ``main`` on ``sequences`` with the cached model and parse its CSV."""
        import DeepLoc2.deeploc2 as deeploc_main

        if not self._loaded or self.model_name != model_name:
            self.load(model_name, device)
        elif self.device != device:
            self.to_device(device)

        # DeepLoc's run_model_* functions construct a fresh model per call. Rebinding the class name in
        # its module to return the cached instance keeps the upstream pipeline (clipping, batching,
        # thresholds, fallbacks, output format) unchanged while loading the weights only once.
        cached = self.model
        setattr(deeploc_main, _MODEL_CLASSES[model_name], lambda: cached)

        logger.update_status(f"Predicting localization for {len(sequences)} sequences")
        with tempfile.TemporaryDirectory(prefix="deeploc2_") as workdir:
            fasta_path = os.path.join(workdir, "input.fasta")
            with open(fasta_path, "w") as handle:
                handle.writelines(f">{_ID_PREFIX}{index}\n{sequence}\n" for index, sequence in enumerate(sequences))
            out_dir = os.path.join(workdir, "out")
            os.mkdir(out_dir)
            args = argparse.Namespace(fasta=fasta_path, output=out_dir, model=model_name, plot=False, device=device)
            deeploc_main.main(args)
            results = glob.glob(os.path.join(out_dir, "results_*.csv"))
            if len(results) != 1:
                raise RuntimeError(f"Expected one DeepLoc results file in {out_dir}, found {results}")
            return {"predictions": parse_results(results[0], len(sequences))}


_model: DeepLoc2Model | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    operation = input_dict["operation"]
    if operation != "predict":
        raise ValueError(f"Unknown operation: {operation}")
    if _model is None:
        _model = DeepLoc2Model()
    result = _model.predict(input_dict["sequences"], input_dict["model"], input_dict.get("device") or "cpu")
    return serialize_output(result)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Device management protocol (required by DeviceManager)
# ---------------------------------------------------------------------------
def to_device(device: str) -> dict[str, Any]:
    """Move the loaded model to the specified device (called by DeviceManager)."""
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage (called by DeviceManager)."""
    from standalone_helpers import get_pytorch_memory_stats

    device = _model.device if _model is not None and _model.device else 0
    return get_pytorch_memory_stats(device)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("Usage: python inference.py <input.json> <output.json>")
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    output = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(output, f)
