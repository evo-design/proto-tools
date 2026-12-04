"""SignalP 6.0 signal peptide prediction worker."""

import os
from typing import Any

from standalone_helpers import get_logger, resolve_weights_dir

logger = get_logger(__name__)

# Variable naming the staged ``signalp-6-package`` directory, checked before the managed cache.
_ENV_VAR = "SIGNALP6_HOME"

# Files a usable staged package must hold, relative to its root (the extracted
# ``signalp-6-package`` directory from DTU's archive).
_PACKAGE_MARKERS = ("setup.py", os.path.join("signalp", "predict.py"))

# Model file (or directory) each mode loads, as named by upstream ``signalp/predict.py``.
_MODEL_FILES = {
    "fast": "distilled_model_signalp6.pt",
    "slow": "ensemble_model_signalp6.pt",
    "slow-sequential": "sequential_models_signalp6",
}

# Upstream looks for model files in the package's installed ``model_weights`` directory. The DTU
# archive ships them in ``models/`` with instructions to copy them there, and installs additional
# modes into ``signalp/model_weights``. Both are searched so no 1.6 GB copy is needed.
_MODEL_SUBDIRS = ("models", os.path.join("signalp", "model_weights"))

# Upstream's default torch thread count, clamped to the CPUs this process may use.
_UPSTREAM_TORCH_THREADS = 8


def _is_package_root(root: str) -> bool:
    """Whether ``root`` looks like an extracted ``signalp-6-package`` directory."""
    return all(os.path.isfile(os.path.join(root, marker)) for marker in _PACKAGE_MARKERS)


def resolve_package_root() -> str:
    """Locate the staged SignalP 6.0 package directory.

    Try ``$SIGNALP6_HOME``, then the managed weights cache (``PROTO_SIGNALP6_WEIGHTS_DIR`` or
    ``PROTO_MODEL_CACHE/signalp6/weights``). An explicitly set variable that does not hold a
    package is an error rather than a fall-through.

    Returns:
        str: Absolute path to the package root, the directory holding ``setup.py``.

    Raises:
        FileNotFoundError: If a configured path is invalid, or nothing is staged.
    """
    explicit = os.environ.get(_ENV_VAR)
    if explicit:
        if not _is_package_root(explicit):
            raise FileNotFoundError(
                f"${_ENV_VAR}={explicit} is not a SignalP 6.0 package root; expected "
                f"{' and '.join(_PACKAGE_MARKERS)} there (the extracted signalp-6-package directory)."
            )
        return os.path.abspath(explicit)

    cache_root = resolve_weights_dir("signalp6")
    if cache_root and _is_package_root(cache_root):
        return os.path.abspath(str(cache_root))
    if os.environ.get("PROTO_SIGNALP6_WEIGHTS_DIR"):
        raise FileNotFoundError(
            f"PROTO_SIGNALP6_WEIGHTS_DIR={cache_root} is not a SignalP 6.0 package root; expected "
            f"{' and '.join(_PACKAGE_MARKERS)} there (the extracted signalp-6-package directory)."
        )
    raise FileNotFoundError(
        "SignalP 6.0 was not found. It is license-gated and cannot be downloaded automatically. "
        f"Set {_ENV_VAR} or PROTO_SIGNALP6_WEIGHTS_DIR to the extracted signalp-6-package directory, "
        f"or copy it into the managed cache ({cache_root or 'unavailable'}). Academic users request it at "
        "https://services.healthtech.dtu.dk/services/SignalP-6.0/ ; see the signalp6 toolkit SETUP.md."
    )


def resolve_model_path(package_root: str, mode: str) -> str:
    """Return the model file or directory ``mode`` loads from a staged package.

    Args:
        package_root (str): The staged package root.
        mode (str): ``fast``, ``slow`` or ``slow-sequential``.

    Returns:
        str: Path to the mode's model file (directory for ``slow-sequential``).

    Raises:
        FileNotFoundError: If the staged package does not include that mode's weights.
    """
    name = _MODEL_FILES[mode]
    candidates = [os.path.join(package_root, subdir, name) for subdir in _MODEL_SUBDIRS]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"SignalP 6.0 mode {mode!r} needs {name}, which is not in the staged package (checked "
        f"{', '.join(candidates)}). Each DTU download includes one mode; request the package for "
        "this mode and add its weights, or use a mode that is installed."
    )


class SignalP6Model:
    """Lazily loaded SignalP 6.0 TorchScript model and the upstream post-processing."""

    def __init__(self) -> None:
        """Initialize without loading weights."""
        self._loaded = False
        self.device = "cpu"
        self._model: Any = None
        self._model_path: str | None = None
        self.version: str | None = None

    def load(self, model_path: str, mode: str) -> None:
        """Load the TorchScript model for ``mode`` (a no-op for the per-call sequential mode)."""
        if self._loaded and self._model_path == model_path:
            return
        import signalp
        import torch

        threads = min(_UPSTREAM_TORCH_THREADS, len(os.sched_getaffinity(0)))
        torch.set_num_threads(threads)
        self.version = signalp.__version__
        if mode == "slow-sequential":
            self._model = None
        else:
            logger.update_status(f"Loading SignalP 6.0 {mode} model")
            self._model = torch.jit.load(model_path)
        self._model_path = model_path
        self._loaded = True

    def predict(self, sequences: list[str], organism: str, mode: str, batch_size: int) -> list[dict[str, Any]]:
        """Run SignalP 6.0 exactly as its ``signalp6`` entry point does, minus file writing.

        Args:
            sequences (list[str]): Protein sequences.
            organism (str): ``other`` or ``eukarya``.
            mode (str): ``fast``, ``slow`` or ``slow-sequential``.
            batch_size (int): Sequences per forward pass.

        Returns:
            list[dict[str, Any]]: Per sequence, ``global_probs`` (six probabilities, merged into
                Sec/SPI for eukarya), ``cleavage_site`` (1-indexed last signal peptide residue,
                or -1) and ``cleavage_site_probability``.
        """
        import numpy as np
        import torch
        from signalp.predict import predict as upstream_predict
        from signalp.sequential_model import predict_sequential
        from signalp.utils import (
            get_cleavage_site_probs,
            get_cleavage_sites,
            postprocess_probabilities,
            postprocess_viterbi,
            resolve_viterbi_marginal_conflicts,
            tokenize_sequence,
        )

        # Same tokenization as utils.model_inputs_from_fasta: truncate to 70, add special
        # tokens, pad to the traced length of 73.
        ids = [tokenize_sequence(sequence[:70], organism) for sequence in sequences]
        ids = [row + [0] * (73 - len(row)) for row in ids]
        input_ids = np.vstack(ids)
        input_mask = (input_ids > 0) * 1
        input_ids_t = torch.LongTensor(input_ids)
        input_mask_t = torch.LongTensor(input_mask)

        logger.update_status(f"Predicting signal peptides for {len(sequences)} sequences")
        if mode == "slow-sequential":
            assert self._model_path is not None
            global_probs, marginal_probs, viterbi_paths = predict_sequential(
                self._model_path, input_ids_t, input_mask_t, batch_size=batch_size
            )
        else:
            global_probs, marginal_probs, viterbi_paths = upstream_predict(
                self._model, input_ids_t, input_mask_t, batch_size=batch_size
            )

        # Steps 1-7 of signalp.predict.main, in the same order.
        cleavage_sites = get_cleavage_sites(viterbi_paths)
        marginal_probs = postprocess_probabilities(marginal_probs, organism)
        viterbi_paths = postprocess_viterbi(viterbi_paths, organism)
        if organism == "eukarya":
            global_probs[:, 1] = global_probs[:, 1:].sum(axis=1)
            global_probs[:, 2:] = 0
        failed = resolve_viterbi_marginal_conflicts(global_probs, marginal_probs, cleavage_sites, viterbi_paths)
        for index in failed:
            logger.warning(f"SignalP could not resolve its decoding for sequence {index + 1}; check that prediction")
        cs_probs = get_cleavage_site_probs(cleavage_sites, viterbi_paths, marginal_probs)
        global_probs = np.clip(global_probs, 0, 1)
        cs_probs = np.clip(cs_probs, 0, 1)

        return [
            {
                "global_probs": [float(p) for p in global_probs[i]],
                "cleavage_site": int(cleavage_sites[i]),
                "cleavage_site_probability": float(cs_probs[i]),
            }
            for i in range(len(sequences))
        ]


_model: SignalP6Model | None = None


def predict(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict signal peptides for a batch of sequences."""
    global _model
    if _model is None:
        _model = SignalP6Model()
    mode = input_dict["mode"]
    model_path = resolve_model_path(resolve_package_root(), mode)
    _model.load(model_path, mode)
    records = _model.predict(input_dict["sequences"], input_dict["organism"], mode, input_dict["batch_size"])
    return {"records": records, "version": _model.version}


_OPERATIONS = {"predict": predict}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Route a dispatch payload to the requested SignalP operation."""
    operation = input_dict["operation"]
    if operation not in _OPERATIONS:
        raise ValueError(f"Unknown operation {operation!r}; expected one of {sorted(_OPERATIONS)}")
    return _OPERATIONS[operation](input_dict)


def to_device(device: str) -> dict[str, Any]:
    """Report device moves as satisfied; the distributed SignalP weights are CPU-traced."""
    return {"success": True, "device": device, "note": "CPU-only TorchScript model"}


def get_memory_stats() -> dict[str, Any]:
    """Report that GPU memory statistics do not apply to this CPU-only tool."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    import json
    import sys

    with open(sys.argv[1]) as handle:
        payload = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(payload), handle)
