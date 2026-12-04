"""ImmuneBuilder (ABodyBuilder2, NanoBodyBuilder2) structure prediction worker."""

import json
import os
import sys
import tempfile
from typing import Any

from standalone_helpers import StatusCounter, get_logger, require_weights_dir

logger = get_logger(__name__)

# Model key -> (ImmuneBuilder class, module holding its PDB header line).
MODELS = {
    "abodybuilder2": ("ABodyBuilder2", "ImmuneBuilder.ABodyBuilder2"),
    "nanobodybuilder2": ("NanoBodyBuilder2", "ImmuneBuilder.NanoBodyBuilder2"),
}
_predictors: dict[str, Any] = {}


def _cpu_threads() -> int:
    """CPUs this worker may use, for OpenMM refinement (never the machine's core count)."""
    return len(os.sched_getaffinity(0))


def _predictor(model: str) -> Any:
    """Load the four networks of one ImmuneBuilder model once per worker, on CPU."""
    if model not in _predictors:
        import importlib

        class_name, module_name = MODELS[model]
        builder = getattr(importlib.import_module(module_name), class_name)
        predictor = builder(weights_dir=require_weights_dir("immunebuilder"))
        # ImmuneBuilder picks CUDA whenever it is visible; this toolkit runs on CPU.
        predictor.device = "cpu"
        for network in predictor.models.values():
            network.to("cpu")
        _predictors[model] = predictor
    return _predictors[model]


def _predict_one(predictor: Any, model: str, sequences: dict[str, str], input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict, rank and (optionally) refine one structure the way ImmuneBuilder's CLI does."""
    import importlib

    from ImmuneBuilder.util import add_errors_as_bfactors  # type: ignore[import-not-found]

    header = importlib.import_module(MODELS[model][1]).header
    prediction = predictor.predict(sequences)
    errors = prediction.error_estimates.mean(0).sqrt().cpu().numpy()
    with tempfile.TemporaryDirectory(prefix="immunebuilder_") as workdir:
        path = os.path.join(workdir, "model.pdb")
        if input_dict["refine"]:
            prediction.save(
                path,
                check_for_strained_bonds=input_dict["check_for_strained_bonds"],
                n_threads=_cpu_threads(),
            )
        else:
            prediction.save_single_unrefined(path, index=prediction.ranking[0])
            add_errors_as_bfactors(path, errors, header=[header])
        with open(path) as handle:
            pdb = handle.read()
    return {"pdb": pdb, "residue_errors": [float(error) for error in errors]}


def predict(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Predict one structure per (VH, VL) pair or VHH."""
    model = input_dict["model"]
    if model not in MODELS:
        raise ValueError(f"immunebuilder: unknown model {model!r}; expected one of {sorted(MODELS)}")
    predictor = _predictor(model)
    predictor.scheme = input_dict["numbering_scheme"]
    results = []
    for heavy, light in StatusCounter(logger, "Predicting structure %d/%d", input_dict["antibodies"]):
        sequences = {"H": heavy} if light is None else {"H": heavy, "L": light}
        results.append(_predict_one(predictor, model, sequences, input_dict))
    return {"results": results}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker and one-shot execution."""
    operation = input_dict.get("operation")
    if operation == "predict":
        return predict(input_dict)
    raise ValueError(f"immunebuilder: unknown operation {operation!r}")


def to_device(device: str) -> dict[str, Any]:
    """ImmuneBuilder runs on CPU in this toolkit; nothing to move."""
    return {"success": True, "device": device, "note": "CPU tool"}


def get_memory_stats() -> dict[str, Any]:
    """Report that the worker uses no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"immunebuilder: usage: {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    output_data = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(output_data, f)
