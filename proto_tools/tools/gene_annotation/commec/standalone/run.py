"""commec standalone runner: runs ``commec screen`` on a FASTA and reads its JSON report.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from standalone_helpers import get_logger

logger = get_logger(__name__)


def _hit(raw: dict[str, Any]) -> dict[str, Any]:
    region = raw.get("region") or {}
    e_value = region.get("e_value")
    return {
        "name": raw.get("name", ""),
        "description": raw.get("description", ""),
        "status": raw["recommendation"]["status"],
        "step": raw["recommendation"]["from_step"],
        "query_start": int(region.get("query_start", 0)),
        "query_end": int(region.get("query_end", 0)),
        "e_value": None if e_value is None or (isinstance(e_value, float) and math.isnan(e_value)) else float(e_value),
        "annotations": raw.get("annotations") or {},
    }


def _query_result(sequence_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    status = raw["status"]
    return {
        "sequence_id": sequence_id,
        "length": int(raw.get("length", 0)),
        "screen_status": status["screen_status"],
        "biorisk": status["biorisk"],
        "protein_taxonomy": status["protein_taxonomy"],
        "nucleotide_taxonomy": status["nucleotide_taxonomy"],
        "low_concern": status["low_concern"],
        "rationale": status.get("rationale", ""),
        "hits": [_hit(h) for h in raw.get("hits", [])],
    }


def run_screen(input_data: dict[str, Any]) -> dict[str, Any]:
    """Run ``commec screen`` once over all sequences of the request.

    Args:
        input_data: Request with ``sequences``, ``sequence_ids``, ``database`` and step switches.

    Returns:
        Dict with ``results`` (one per sequence, in input order), ``commec_version`` and ``database_revisions``.
    """
    sequence_ids: list[str] = input_data["sequence_ids"]
    num_threads = input_data["num_threads"] or len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fasta = tmp_dir / "query.fasta"
        fasta.write_text(
            "".join(f">{sid}\n{seq}\n" for sid, seq in zip(sequence_ids, input_data["sequences"], strict=True))
        )
        out_dir = tmp_dir / "out"
        out_dir.mkdir()
        cmd = [
            str(Path(sys.executable).parent / "commec"),
            "screen",
            "--databases",
            input_data["database"],
            "--threads",
            str(num_threads),
            "--output",
            str(out_dir),
            "--force",
        ]
        if input_data["skip_taxonomy_search"]:
            cmd.append("--skip-tx")
        if input_data["skip_nt_search"]:
            cmd.append("--skip-nt")
        cmd.append(str(fasta))
        logger.update_status(f"Screening {len(sequence_ids)} sequences")
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_dir)
        reports = sorted(out_dir.glob("*.output.json"))
        if proc.returncode != 0 or not reports:
            tail = " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
            raise RuntimeError(f"commec: screen failed (exit {proc.returncode}): {tail}")
        report = json.loads(reports[0].read_text())

    queries = report.get("queries", {})
    missing = [sid for sid in sequence_ids if sid not in queries]
    if missing:
        raise RuntimeError(f"commec: report has no result for {missing}")
    return {
        "results": [_query_result(sid, queries[sid]) for sid in sequence_ids],
        "commec_version": report.get("commec_info", {}).get("commec_version"),
        "database_revisions": report.get("database_info", {}).get("revisions"),
    }


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker execution."""
    return run_screen(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """CLI tool with no resident model, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"commec: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
