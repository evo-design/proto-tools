"""Standalone IPknot runner: folds a batch of RNA sequences with the ipknot CLI.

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

_HEADER = re.compile(r"^>(seq_\d+)$")


def _build_command(fasta: Path, input_dict: dict[str, Any]) -> list[str]:
    """Translate the dispatch payload into ipknot CLI arguments."""
    command = [str(Path(sys.prefix) / "bin" / "ipknot"), "-e", input_dict["model"]]
    for level in input_dict["thresholds"]:
        command += ["-t", level]
    command += ["-r", str(input_dict["refinement"]), "--beam-size", str(input_dict["beam_size"])]
    if input_dict["allow_isolated"]:
        command.append("-i")
    if not input_dict["levelwise"]:
        command.append("-u")
    command.append(str(fasta))
    return command


def _parse_output(stdout: str, count: int) -> list[dict[str, Any]]:
    """Parse ipknot FASTA-style output (header, sequence, structure) in input order."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if len(lines) != 3 * count:
        raise ValueError(f"ipknot: expected {3 * count} output lines for {count} sequences, got {len(lines)}")
    results = []
    for index in range(count):
        header, sequence, structure = lines[3 * index : 3 * index + 3]
        match = _HEADER.match(header)
        if match is None or match.group(1) != f"seq_{index}":
            raise ValueError(f"ipknot: unexpected output header {header!r} for sequence {index}")
        results.append({"sequence": sequence, "structure": structure})
    return results


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold every sequence in one ipknot call and return per-sequence structures."""
    if input_dict["operation"] != "predict":
        raise ValueError(f"ipknot: unknown operation {input_dict['operation']!r}; valid: ['predict']")
    sequences = input_dict["sequences"]
    logger.update_status(f"Folding {len(sequences)} sequences")
    with tempfile.TemporaryDirectory() as tmp:
        fasta = Path(tmp) / "input.fa"
        fasta.write_text("".join(f">seq_{index}\n{sequence}\n" for index, sequence in enumerate(sequences)))
        proc = subprocess.run(_build_command(fasta, input_dict), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ipknot: exited with code {proc.returncode}: {proc.stderr.strip()[-2000:]}")
    return {"results": _parse_output(proc.stdout, len(sequences))}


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
