"""Standalone DeepTMHMM 2 topology predictor, run through the upstream ``dtm2`` command line."""

import json
import os
import subprocess
import sys
import tempfile
from typing import Any

from standalone_helpers import get_logger, get_subprocess_device_env, resolve_weights_dir

logger = get_logger(__name__)

# Upstream's Python API (``DeepTMHMM2.predict``) passes each model's per-batch list of topology strings
# where a single string is expected, so at the pinned commit it labels every protein "Globular" with one
# segment. The command line unbatches correctly and is the documented interface, so the worker runs it.


def predict_topology(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Run ``dtm2`` on the sequences and return one record per sequence, in input order."""
    from deeptmhmm2_predictor.constants import MEMBRANE_TYPE_NAMES  # type: ignore[import-not-found]

    sequences = input_dict["sequences"]
    device = str(input_dict["device"])
    ids = [f"seq_{index}" for index in range(len(sequences))]
    threads = len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="deeptmhmm_") as workdir:
        fasta = os.path.join(workdir, "input.fasta")
        with open(fasta, "w") as handle:
            handle.writelines(f">{seq_id}\n{sequence}\n" for seq_id, sequence in zip(ids, sequences, strict=True))
        out_dir = os.path.join(workdir, "out")
        command = [
            sys.executable,
            "-m",
            "deeptmhmm2_predictor.main",
            fasta,
            out_dir,
            "--model-dir",
            resolve_weights_dir("deeptmhmm"),
            "--device",
            # get_subprocess_device_env narrows CUDA_VISIBLE_DEVICES to the allocated GPU, which dtm2 then sees as cuda.
            "cuda" if device.startswith("cuda") else "cpu",
            "--threads",
            str(threads),
        ]
        if input_dict["simplify_io"]:
            command.append("--simplify-io")
        logger.update_status(f"Predicting topology for {len(sequences)} sequences")
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False, env=get_subprocess_device_env(device)
        )
        if completed.returncode != 0:
            raise RuntimeError(f"dtm2 exited with code {completed.returncode}:\n{completed.stderr[-4000:]}")
        with open(os.path.join(out_dir, "predictions.json")) as handle:
            # The last entry is a run-metadata record, not a prediction.
            by_id = {record["id"]: record for record in json.load(handle) if "id" in record}

    missing = [seq_id for seq_id in ids if seq_id not in by_id]
    if missing:
        raise RuntimeError(f"dtm2 returned no prediction for {missing}")
    records = []
    for seq_id in ids:
        record = by_id[seq_id]
        probabilities = record["membrane_types_probabilities"]
        records.append(
            {
                "type": record["type"],
                "membrane_types": record["membrane_types"],
                "membrane_type_probabilities": {
                    name: float(probabilities[index]) for index, name in MEMBRANE_TYPE_NAMES.items()
                },
                "topology_string": record["topology_string"],
                "segments": [[name, int(start), int(end)] for name, start, end in record["segments"]],
            }
        )
    return {"predictions": records}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Route a request to its operation."""
    operation = input_dict.get("operation")
    if operation != "predict_topology":
        raise ValueError(f"Unknown deeptmhmm operation: {operation!r}")
    return predict_topology(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """Report the device; each call starts a fresh ``dtm2`` process, so nothing stays loaded."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report GPU memory usage (called by DeviceManager)."""
    from standalone_helpers import get_pytorch_memory_stats

    return get_pytorch_memory_stats(device=0)  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("deeptmhmm: usage: python inference.py <input_json_path> <output_json_path>")
    with open(sys.argv[1]) as handle:
        input_data = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(input_data), handle)
