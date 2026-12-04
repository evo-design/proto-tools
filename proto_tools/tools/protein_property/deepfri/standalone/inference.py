"""Standalone DeepFRI DeepCNN inference worker."""

import json
import os
import sys
from typing import Any

from standalone_helpers import StatusCounter, get_logger

logger = get_logger(__name__)

# Bundled checkpoint name -> directory under the toolkit's weights dir that setup.sh extracts into.
_BUNDLED_CHECKPOINTS: dict[str, str] = {"newest": "newest_trained_models"}

# Upstream model file stems (``trained_models/model_config.json``, "cnn" section) per ontology.
_MODEL_STEMS: dict[str, str] = {
    "mf": "DeepCNN-MERGED_molecular_function",
    "bp": "DeepCNN-MERGED_biological_process",
    "cc": "DeepCNN-MERGED_cellular_component",
    "ec": "DeepCNN-MERGED_enzyme_commission",
}


def _checkpoint_dir(model_checkpoint: str) -> str:
    """Resolve a bundled checkpoint name or a user directory to the directory holding the .hdf5 files."""
    if model_checkpoint in _BUNDLED_CHECKPOINTS:
        from standalone_helpers import resolve_weights_dir

        weights_dir = resolve_weights_dir("deepfri")
        if weights_dir is None:
            raise FileNotFoundError("DeepFRI weights directory could not be resolved; rerun the env setup")
        directory = os.path.join(weights_dir, _BUNDLED_CHECKPOINTS[model_checkpoint])
    else:
        directory = os.path.expanduser(model_checkpoint)
    if not os.path.isdir(directory):
        raise FileNotFoundError(
            f"DeepFRI checkpoint not found: {directory!r}. Use 'newest' or a directory of DeepCNN .hdf5 files."
        )
    return directory


class DeepFRIModels:
    """Lazily loaded DeepCNN heads, one per ontology, from a single checkpoint directory."""

    def __init__(self) -> None:
        """Start with no heads loaded."""
        self._loaded = False
        self.model_checkpoint: str | None = None
        self.heads: dict[str, dict[str, Any]] = {}
        self.device = "cpu"

    def _head(self, ontology: str) -> dict[str, Any]:
        """Load one ontology's model and term vocabulary, as upstream ``Predictor._load_model`` does."""
        if ontology not in self.heads:
            import tensorflow as tf
            from deepfrier.layers import (  # type: ignore[import-not-found]
                FuncPredictor,
                GraphConv,
                MultiGraphConv,
                SumPooling,
            )

            assert self.model_checkpoint is not None
            prefix = os.path.join(_checkpoint_dir(self.model_checkpoint), _MODEL_STEMS[ontology])
            logger.update_status(f"Loading DeepFRI {ontology.upper()} model")
            model = tf.keras.models.load_model(
                prefix + ".hdf5",
                custom_objects={
                    "MultiGraphConv": MultiGraphConv,
                    "GraphConv": GraphConv,
                    "FuncPredictor": FuncPredictor,
                    "SumPooling": SumPooling,
                },
            )
            with open(prefix + "_model_params.json") as handle:
                metadata = json.load(handle)
            self.heads[ontology] = {"model": model, "terms": metadata["goterms"], "names": metadata["gonames"]}
        return self.heads[ontology]

    def predict(self, sequences: list[str], ontologies: list[str], model_checkpoint: str) -> dict[str, Any]:
        """Score every sequence with every requested head (upstream ``Predictor.predict``, gcn=False)."""
        from deepfrier.utils import seq2onehot  # type: ignore[import-not-found]

        if model_checkpoint != self.model_checkpoint:
            self.heads = {}
            self.model_checkpoint = model_checkpoint
        self._loaded = True

        out: dict[str, Any] = {}
        for ontology in ontologies:
            head = self._head(ontology)
            scores = []
            for sequence in StatusCounter(logger, f"Predicting {ontology.upper()} terms %d/%d", sequences):
                onehot = seq2onehot(sequence)
                onehot = onehot.reshape(1, *onehot.shape)
                y = head["model"](onehot, training=False).numpy()[:, :, 0].reshape(-1)
                scores.append([float(value) for value in y])
            out[ontology] = {"terms": list(head["terms"]), "names": list(head["names"]), "scores": scores}
        return {"heads": out}


_models: DeepFRIModels | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Route a request to the DeepFRI worker."""
    global _models
    operation = input_dict.get("operation", "predict_sequences")
    if operation != "predict_sequences":
        raise ValueError(f"Unknown DeepFRI operation: {operation}")
    if _models is None:
        _models = DeepFRIModels()
    return _models.predict(input_dict["sequences"], input_dict["ontologies"], input_dict["model_checkpoint"])


def to_device(device: str) -> dict[str, Any]:
    """DeepFRI runs on CPU only, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CPU-only TensorFlow model"}


def get_memory_stats() -> dict[str, Any]:
    """Report that GPU memory accounting does not apply."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        input_data = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(input_data), handle)
