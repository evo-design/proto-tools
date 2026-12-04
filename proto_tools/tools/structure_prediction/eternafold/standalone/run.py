"""Standalone EternaFold runner: folds a batch of RNA sequences with the contrafold CLI and EternaFold parameters.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from standalone_helpers import get_logger

logger = get_logger(__name__)

_BIN = Path(sys.prefix) / "bin" / "contrafold"
_PARAMS = Path(sys.prefix) / "share" / "eternafold" / "EternaFoldParams.v1"
_PARTITION = re.compile(r'^Log partition coefficient for "(?P<path>[^"]+)": (?P<value>\S+)$')


def _destination(root: Path, name: str, count: int) -> Path:
    """Return the --parens/--posteriors argument; contrafold writes to a file for one input, a directory for several."""
    if count == 1:
        root.mkdir()
        return root / name
    return root


def _predict_command(files: list[Path], parens: Path, posteriors: Path | None, input_dict: dict[str, Any]) -> list[str]:
    """Translate the dispatch payload into a contrafold predict call that writes structures (and posteriors)."""
    command = [str(_BIN), "predict", *map(str, files), "--params", str(_PARAMS)]
    if input_dict["estimator"] == "viterbi":
        command.append("--viterbi")
    else:
        if input_dict["estimator"] == "centroid":
            command.append("--centroid")
        command += ["--gamma", repr(float(input_dict["gamma"]))]
    command += ["--parens", str(parens)]
    if posteriors is not None:
        command += ["--posteriors", repr(float(input_dict["pair_probability_cutoff"])), str(posteriors)]
    return command


def _parse_parens(text: str, expected_sequence: str) -> str:
    """Return the structure from a contrafold parens file (>name, sequence, >structure, structure)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 4 or lines[2] != ">structure":
        raise ValueError(f"eternafold: unexpected parens output with {len(lines)} lines")
    sequence, structure = lines[1].upper(), lines[3]
    if sequence != expected_sequence or len(structure) != len(sequence):
        raise ValueError("eternafold: parens output does not match its input sequence")
    return structure


def _parse_posteriors(text: str, length: int) -> list[dict[str, Any]]:
    """Parse contrafold's sparse BPSEQ posteriors ('i base j:p j:p ...') into 1-indexed i < j records."""
    pairs = []
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if len(rows) != length:
        raise ValueError(f"eternafold: expected {length} posterior rows, got {len(rows)}")
    for row in rows:
        i = int(row[0])
        for entry in row[2:]:
            j, probability = entry.split(":")
            pairs.append({"i": i, "j": int(j), "probability": float(probability)})
    return pairs


def _parse_partition(stdout: str, files: list[Path]) -> list[float]:
    """Read one log partition coefficient per input file from contrafold --partition stdout."""
    values: dict[str, float] = {}
    for line in stdout.splitlines():
        match = _PARTITION.match(line.strip())
        if match is not None:
            values[match.group("path")] = float(match.group("value"))
    missing = [str(path) for path in files if str(path) not in values]
    if missing:
        raise ValueError(f"eternafold: no log partition coefficient for {len(missing)} of {len(files)} inputs")
    return [values[str(path)] for path in files]


def _run(command: list[str]) -> str:
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"eternafold: contrafold exited with code {proc.returncode}: {proc.stderr.strip()[-2000:]}")
    return proc.stdout


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold every sequence with one contrafold predict call and one --partition call."""
    if input_dict["operation"] != "predict":
        raise ValueError(f"eternafold: unknown operation {input_dict['operation']!r}; valid: ['predict']")
    sequences = input_dict["sequences"]
    count = len(sequences)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "in").mkdir()
        files = []
        for index, sequence in enumerate(sequences):
            path = root / "in" / f"seq_{index}"
            path.write_text(f"{sequence}\n")
            files.append(path)
        parens = _destination(root / "parens", "seq_0", count)
        posteriors = None
        if input_dict["return_pair_probabilities"]:
            posteriors = _destination(root / "posteriors", "seq_0", count)

        logger.update_status(f"Folding {count} sequences")
        _run(_predict_command(files, parens, posteriors, input_dict))
        logger.update_status(f"Computing partition functions for {count} sequences")
        log_partition = _parse_partition(
            _run([str(_BIN), "predict", *map(str, files), "--params", str(_PARAMS), "--partition"]), files
        )

        results = []
        for index, sequence in enumerate(sequences):
            structure = _parse_parens((root / "parens" / f"seq_{index}").read_text(), sequence)
            pairs = None
            if posteriors is not None:
                pairs = _parse_posteriors((root / "posteriors" / f"seq_{index}").read_text(), len(sequence))
            results.append(
                {
                    "sequence": sequence,
                    "structure": structure,
                    "log_partition_coefficient": log_partition[index],
                    "pair_probabilities": pairs,
                }
            )
    return {"results": results}


def to_device(device: str) -> dict[str, Any]:
    """Passthrough for CLI tool - automatically unloads after each call."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that GPU memory accounting is inapplicable."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    with open(sys.argv[1]) as handle:
        input_data = json.load(handle)
    with open(sys.argv[2], "w") as handle:
        json.dump(dispatch(input_data), handle)
