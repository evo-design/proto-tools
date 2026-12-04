"""NetSolP-1.0 solubility and usability prediction runner."""

import os
import pickle
from typing import Any

from standalone_helpers import get_logger, resolve_weights_dir

logger = get_logger(__name__)

# predict.py keeps only the first 1022 residues of each sequence.
_MAX_RESIDUES = 1022
_NUM_FOLDS = 5

# predict.py tokenizes every model type with this alphabet, including the ESM-1b models.
_ALPHABET_RELPATH = os.path.join("models", "ESM12_alphabet.pkl")
_ENV_VARS = ("NETSOLP_HOME",)

_PREDICTION_NAMES = {"solubility": "Solubility", "usability": "Usability"}
_FOLD_MODEL_TYPES = {"esm1b": ["ESM1b"], "esm12": ["ESM12"], "both": ["ESM12", "ESM1b"]}

# ONNX sessions are expensive to build (the ESM-1b folds are 650 MB each), so a persistent worker
# keeps every session it has opened. Session state does not carry across calls.
_sessions: dict[str, Any] = {}
_alphabets: dict[str, "_Alphabet"] = {}


class _Alphabet:
    """Attribute holder for the pickled fair-esm ``Alphabet`` shipped with NetSolP.

    The pickle is loaded into this class instead of fair-esm's, so the worker needs neither
    torch nor fair-esm, and the unpickler can build no other class.
    """

    tok_to_idx: dict[str, int]
    unk_idx: int
    padding_idx: int
    cls_idx: int
    eos_idx: int
    prepend_bos: bool
    append_eos: bool

    def get_idx(self, token: str) -> int:
        """Return the token index, falling back to the unknown token as fair-esm does."""
        return self.tok_to_idx.get(token, self.unk_idx)


class _AlphabetUnpickler(pickle.Unpickler):
    """Unpickler that maps fair-esm's ``Alphabet`` onto ``_Alphabet`` and refuses anything else."""

    def find_class(self, module: str, name: str) -> Any:
        """Resolve only the alphabet class and the builtins its state uses."""
        if name == "Alphabet" and module.startswith("esm"):
            return _Alphabet
        if module == "builtins" and name in {"list", "dict", "tuple", "set", "frozenset"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected class {module}.{name} in the NetSolP alphabet pickle")


def _require_install(root: str, source: str) -> str:
    """Validate an install root, or fail naming where the setting came from."""
    if not os.path.isfile(os.path.join(root, _ALPHABET_RELPATH)):
        raise FileNotFoundError(
            f"{source} is set to {root!r} but {_ALPHABET_RELPATH} was not found there. Point it at the "
            "extracted NetSolP-1.0 root, the directory that holds models/."
        )
    return root


def resolve_install(netsolp_dir: str | None = None) -> str:
    """Locate the NetSolP-1.0 install root.

    Try the explicit ``netsolp_dir`` config field, then ``NETSOLP_HOME``, then the managed weights
    cache (which honors ``PROTO_NETSOLP_WEIGHTS_DIR``). An explicit setting that is invalid fails
    rather than falling through to another install.

    Args:
        netsolp_dir (str | None): Explicit install root, or None. An empty string counts as unset.

    Returns:
        str: The install root, which holds ``models/``.

    Raises:
        FileNotFoundError: If an explicit setting is invalid, or nothing is provisioned.
    """
    if netsolp_dir:
        return _require_install(netsolp_dir, "config.netsolp_dir")
    for var in _ENV_VARS:
        root = os.environ.get(var)
        if root:
            return _require_install(root, f"${var}")
    cache_root: str | None = resolve_weights_dir("netsolp")
    if cache_root and os.path.isfile(os.path.join(cache_root, _ALPHABET_RELPATH)):
        return cache_root
    raise FileNotFoundError(
        "NetSolP-1.0 was not found. It is not downloaded automatically. Download "
        "netsolp-1.0.ALL.tar.gz from https://services.healthtech.dtu.dk/services/NetSolP-1.0/, extract it, "
        "and set config.netsolp_dir or $NETSOLP_HOME / $PROTO_NETSOLP_WEIGHTS_DIR to the extracted root, "
        f"or extract it into the managed cache ({cache_root or 'unavailable'}). See the toolkit SETUP.md."
    )


def _num_threads() -> int:
    """CPUs this process may run on, which a Slurm or cgroup allocation bounds."""
    return max(1, len(os.sched_getaffinity(0)))


def _load_alphabet(root: str) -> _Alphabet:
    path = os.path.join(root, _ALPHABET_RELPATH)
    if path not in _alphabets:
        with open(path, "rb") as handle:
            alphabet = _AlphabetUnpickler(handle).load()
        if not isinstance(alphabet, _Alphabet):
            raise TypeError(f"{path} does not hold an ESM alphabet")
        _alphabets[path] = alphabet
    return _alphabets[path]


def _session(path: str) -> Any:
    import onnxruntime

    if path not in _sessions:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"NetSolP model {path} is missing; the install is incomplete")
        options = onnxruntime.SessionOptions()
        threads = _num_threads()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        _sessions[path] = onnxruntime.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
    return _sessions[path]


def encode(sequence: str, alphabet: _Alphabet) -> dict[str, Any]:
    """Encode one sequence the way NetSolP's ``BatchConverter`` does for a batch of one.

    Args:
        sequence (str): Protein sequence, already truncated to 1022 residues.
        alphabet (_Alphabet): The NetSolP ESM alphabet.

    Returns:
        dict[str, Any]: ``tokens`` (1, T) int64, ``lengths`` (1,) int64 and ``mask`` (1, T) bool, where
            the mask is True on residue tokens only.
    """
    import numpy as np

    ids = [alphabet.get_idx(residue) for residue in sequence]
    if alphabet.prepend_bos:
        ids.insert(0, alphabet.cls_idx)
    if alphabet.append_eos:
        ids.append(alphabet.eos_idx)
    tokens = np.asarray([ids], dtype=np.int64)
    mask = (tokens != alphabet.padding_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
    return {"tokens": tokens, "lengths": np.asarray([len(sequence)], dtype=np.int64), "mask": mask}


def _raw_output(session: Any, encoded: dict[str, Any]) -> float:
    import numpy as np

    names = [node.name for node in session.get_inputs()]
    feeds = {names[0]: encoded["tokens"], names[1]: encoded["lengths"], names[2]: encoded["mask"]}
    return float(np.asarray(session.run(None, feeds)[0]).reshape(-1)[0])


def _sigmoid(value: float) -> float:
    import math

    return 1.0 / (1.0 + math.exp(-value))


def predict(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Score every sequence for the requested prediction types with the requested model.

    For the fold ensembles, raw outputs are averaged across model types within a fold, passed through
    a sigmoid, and the five fold probabilities are averaged, matching upstream ``predict.py``.
    """
    root = resolve_install(input_dict.get("netsolp_dir"))
    alphabet = _load_alphabet(root)
    model_type = input_dict["model_type"]
    prediction_type = input_dict["prediction_type"]
    targets = ["solubility", "usability"] if prediction_type == "both" else [prediction_type]
    models_dir = os.path.join(root, "models")
    sequences = input_dict["sequences"]

    records: list[dict[str, Any]] = [{} for _ in sequences]
    for target in targets:
        name = _PREDICTION_NAMES[target]
        if model_type == "distilled":
            paths = [[os.path.join(models_dir, f"{name}_ESM1b_distilled_quantized.onnx")]]
        else:
            paths = [
                [
                    os.path.join(models_dir, f"{name}_{arch}_{fold}_quantized.onnx")
                    for arch in _FOLD_MODEL_TYPES[model_type]
                ]
                for fold in range(_NUM_FOLDS)
            ]
        logger.update_status(f"Loading NetSolP {target} models")
        fold_sessions = [[_session(path) for path in fold_paths] for fold_paths in paths]
        for index, sequence in enumerate(sequences):
            logger.update_status(f"Predicting {target} {index + 1}/{len(sequences)}")
            encoded = encode(sequence[:_MAX_RESIDUES], alphabet)
            fold_probs = []
            for sessions in fold_sessions:
                raw = sum(_raw_output(session, encoded) for session in sessions) / len(sessions)
                fold_probs.append(_sigmoid(raw))
            records[index][target] = sum(fold_probs) / len(fold_probs)
            if model_type != "distilled":
                records[index][f"{target}_per_fold"] = fold_probs

    return {"records": records}


_OPERATIONS = {"predict": predict}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Route a dispatch payload to the requested NetSolP operation."""
    operation = input_dict["operation"]
    if operation not in _OPERATIONS:
        raise ValueError(f"Unknown operation {operation!r}; expected one of {sorted(_OPERATIONS)}")
    return _OPERATIONS[operation](input_dict)


def to_device(device: str) -> dict[str, Any]:
    """Report device moves as satisfied because NetSolP runs on CPU through ONNX Runtime."""
    return {"success": True, "device": device, "note": "CPU ONNX tool"}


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
