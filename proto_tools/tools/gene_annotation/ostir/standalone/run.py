"""OSTIR standalone runner for ToolInstance venv execution.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import json
import sys
from typing import Any

from standalone_helpers import StatusCounter, get_logger

logger = get_logger(__name__)


# =============================================================================
# Implementation
# =============================================================================
def _prediction_to_dict(prediction: dict[str, Any]) -> dict[str, Any]:
    """Project one upstream OSTIR result row onto the contract's field names."""
    return {
        "start_codon": str(prediction["start_codon"]),
        "start_position": int(prediction["start_position"]),
        "expression": float(prediction["expression"]),
        "rbs_distance_bp": int(prediction["RBS_distance_bp"]),
        "dG_total": float(prediction["dG_total"]),
        "dG_rRNA_mRNA": float(prediction["dG_rRNA:mRNA"]),
        "dG_mRNA": float(prediction["dG_mRNA"]),
        "dG_spacing": float(prediction["dG_spacing"]),
        "dG_standby": float(prediction["dG_standby"]),
        "dG_start_codon": float(prediction["dG_start_codon"]),
    }


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Run OSTIR on each input mRNA and emit one result per sequence, in input order."""
    from ostir import run_ostir  # type: ignore[import-not-found]

    config = input_dict["config"]
    items = zip(input_dict["sequences"], input_dict["sequence_ids"], input_dict["start_positions"], strict=True)

    results = []
    for seq, seq_id, start in StatusCounter(
        logger, "Scoring sequence %d/%d", items, total=len(input_dict["sequences"])
    ):
        # verbosity=0 keeps OSTIR off stdout. With a start position and no end, OSTIR
        # evaluates exactly that codon; with neither, every start codon in the sequence.
        predictions = run_ostir(
            seq,
            start=start,
            name=seq_id,
            aSD=config["anti_shine_dalgarno"],
            threads=int(config["threads"]),
            circular=bool(config["circular"]),
            verbosity=0,
        )
        results.append({"sequence_id": seq_id, "predictions": [_prediction_to_dict(p) for p in predictions]})

    return {"results": results}


# =============================================================================
# Device protocol (CPU-only tool)
# =============================================================================
def to_device(device: str) -> dict[str, Any]:
    """No-op for CPU tools; workers unload between calls."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """OSTIR runs on CPU, so there is no GPU memory to report."""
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
