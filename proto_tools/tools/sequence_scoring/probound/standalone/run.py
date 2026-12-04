"""ProBoundTools standalone runner for ToolInstance venv execution.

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

from standalone_helpers import StatusCounter, get_logger, resolve_weights_dir

logger = get_logger(__name__)

_PREFIX = Path(sys.executable).parent.parent
_JAR = _PREFIX / "opt" / "ProBoundTools" / "ProBoundTools" / "target" / "ProBound-jar-with-dependencies.jar"
_JAVA = Path(sys.executable).parent / "java"
_MOTIFCENTRAL_FILE = "MotifCentral.v1.0.0.json"
_FIT_ID = re.compile(r"^\d+$")


# =============================================================================
# Implementation
# =============================================================================
def _model_file(model_checkpoint: str, tmp: Path) -> Path:
    """Return a scoring-model JSON: the user's file, or the MotifCentral fit with that ID."""
    if not _FIT_ID.match(model_checkpoint):
        path = Path(model_checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"probound: model file not found: {path}")
        return path
    catalog = Path(resolve_weights_dir("probound")) / _MOTIFCENTRAL_FILE
    with open(catalog) as f:
        models = json.load(f)
    fit_id = int(model_checkpoint)
    matches = [m for m in models if m["metadata"]["fit_id"] == fit_id]
    if not matches:
        raise ValueError(f"probound: fit ID {fit_id} is not in {_MOTIFCENTRAL_FILE}")
    path = tmp / f"motifcentral_{fit_id}.json"
    path.write_text(json.dumps(matches[0]))
    return path


def _affinity_sums(model: Path, sequences: list[str], tmp: Path) -> dict[str, float]:
    """Score sequences of one length with ProBoundTools bindingModeScores(sum), keyed by sequence.

    ``bindingModeScores`` sums the relative affinity over every offset on both strands. The
    ``affinitySum`` command is not used: it evaluates the model's SELEX count-table setup and
    does not return the per-sequence site sum for sequences longer than the binding site.
    """
    seq_file = tmp / f"sequences_{len(sequences[0])}.txt"
    out_file = tmp / f"affinity_{len(sequences[0])}.tsv"
    seq_file.write_text("".join(f"{s}\n" for s in sequences))
    # addNScoring() is not used: at a79b75f0 it changes the scores of sequences longer than the
    # binding site (fit 12715: a consensus CTCF site in 42 bp drops from 1.0 to 2.8e-4).
    command = f"loadScoringModel({model}).inputTXT({seq_file}).bindingModeScores({out_file},sum)"
    proc = subprocess.run(
        [str(_JAVA), "-Xmx4g", "-cp", str(_JAR), "proBoundTools/App", "-c", command],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not out_file.is_file():
        raise RuntimeError(f"probound: ProBoundTools failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
    scores: dict[str, float] = {}
    for line in out_file.read_text().splitlines():
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(
                "probound: expected one binding mode ('sequence<TAB>affinity' lines); models with several "
                f"specific binding modes are not supported. Got {line!r}"
            )
        scores[fields[0]] = float(fields[1])
    return scores


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Score each sequence; ProBoundTools needs equal lengths per run, so group by length."""
    sequences = input_dict["sequences"]
    by_length: dict[int, list[str]] = {}
    for seq in dict.fromkeys(sequences):
        by_length.setdefault(len(seq), []).append(seq)

    scores: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        model = _model_file(input_dict["model_checkpoint"], tmp)
        for group in StatusCounter(logger, "Scoring length group %d/%d", list(by_length.values())):
            scores.update(_affinity_sums(model, group, tmp))

    missing = [s for s in dict.fromkeys(sequences) if s not in scores]
    if missing:
        raise RuntimeError(f"probound: ProBoundTools returned no score for {len(missing)} sequence(s)")
    return {
        "results": [
            {"sequence_id": sid, "affinity_sum": scores[seq]}
            for sid, seq in zip(input_dict["sequence_ids"], sequences, strict=True)
        ]
    }


# =============================================================================
# Device protocol (CPU-only tool)
# =============================================================================
def to_device(device: str) -> dict[str, Any]:
    """No-op for CPU tools; workers unload between calls."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """ProBoundTools runs on CPU, so there is no GPU memory to report."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


# =============================================================================
# Entry point (called by ToolInstance)
# =============================================================================
if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        input_data = json.load(f)
    output = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(output, f)
