"""DefenseFinder standalone runner: runs ``defense-finder run`` per sequence and parses its tables.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from standalone_helpers import StatusCounter, get_logger, require_weights_dir

logger = get_logger(__name__)

# Model packages setup.sh installs under <weights>/models, with their pinned versions.
MODEL_PACKAGES = {"defense-finder-models": "3.1.0", "CasFinder": "3.1.0"}
_ANTIDEFENSE_FLAGS = {"off": [], "also": ["--antidefensefinder"], "only": ["--antidefensefinder-only"]}
_PRT_HEADER = re.compile(r"^>(\S+) # (\d+) # (\d+) # (-?1) #")


def _models_dir() -> Path:
    models = Path(require_weights_dir("defensefinder")) / "models"
    missing = [name for name in MODEL_PACKAGES if not (models / name / "metadata.yml").is_file()]
    if missing:
        raise FileNotFoundError(f"defensefinder: model packages {missing} missing under {models}; rebuild the env")
    return models


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _cds_coordinates(prt: Path) -> dict[str, tuple[int, int, str]]:
    """Map each predicted protein ID to (start, end, strand) from pyrodigal's translation headers."""
    coords = {}
    for line in prt.read_text().splitlines():
        match = _PRT_HEADER.match(line)
        if match:
            coords[match.group(1)] = (int(match.group(2)), int(match.group(3)), "+" if match.group(4) == "1" else "-")
    return coords


def _gene_position(gene: dict[str, Any]) -> int:
    return int(gene["position"])


def _run_one(sequence: str, sequence_id: str, input_data: dict[str, Any], models: Path, tmp: Path) -> dict[str, Any]:
    work = tmp / sequence_id
    work.mkdir()
    fasta = work / f"{sequence_id}.fna"
    fasta.write_text(f">{sequence_id}\n{sequence}\n")
    out_dir = work / "out"
    num_threads = input_data["num_threads"] or len(os.sched_getaffinity(0))
    cmd = [
        str(Path(sys.executable).parent / "defense-finder"),
        "run",
        str(fasta),
        "--out-dir",
        str(out_dir),
        "--workers",
        str(num_threads),
        "--coverage",
        str(input_data["coverage"]),
        "--models-dir",
        str(models),
        "--index-dir",
        str(work / "index"),
        "--skip-model-version-check",
    ]
    if not input_data["use_gathering_cutoffs"]:
        cmd.append("--no-cut-ga")
    cmd += _ANTIDEFENSE_FLAGS[input_data["antidefense"]]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=work)
    if proc.returncode != 0:
        tail = " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-5:])
        raise RuntimeError(f"defensefinder: {sequence_id} failed (exit {proc.returncode}): {tail}")

    coords = _cds_coordinates(out_dir / f"{sequence_id}.prt")
    genes_by_system: dict[str, list[dict[str, Any]]] = {}
    for row in _read_tsv(out_dir / f"{sequence_id}_defense_finder_genes.tsv"):
        start, end, strand = coords[row["hit_id"]]
        gene: dict[str, Any] = {
            "protein_id": row["hit_id"],
            "gene_name": row["gene_name"],
            "sys_id": row["sys_id"],
            "position": int(row["hit_pos"]),
            "start": start,
            "end": end,
            "strand": strand,
            "i_evalue": float(row["hit_i_eval"]),
            "score": float(row["hit_score"]),
            "profile_coverage": float(row["hit_profile_cov"]),
            "sequence_coverage": float(row["hit_seq_cov"]),
            "hit_status": row["hit_status"],
        }
        genes_by_system.setdefault(row["sys_id"], []).append(gene)
    for genes in genes_by_system.values():
        genes.sort(key=_gene_position)
    systems = [
        {
            "sys_id": row["sys_id"],
            "type": row["type"],
            "subtype": row["subtype"],
            "activity": row["activity"],
            "genes": genes_by_system.get(row["sys_id"], []),
        }
        for row in _read_tsv(out_dir / f"{sequence_id}_defense_finder_systems.tsv")
    ]
    return {"sequence_id": sequence_id, "num_proteins": len(coords), "systems": systems}


def _defensefinder_version() -> str | None:
    proc = subprocess.run(
        [str(Path(sys.executable).parent / "defense-finder"), "version"], capture_output=True, text=True
    )
    match = re.search(r"version (\S+)", proc.stdout + proc.stderr)
    return match.group(1) if match else None


def run_defensefinder(input_data: dict[str, Any]) -> dict[str, Any]:
    """Run DefenseFinder on each sequence of the request.

    Args:
        input_data: Request with ``sequences``, ``sequence_ids`` and the search settings.

    Returns:
        Dict with ``results`` (one per sequence, in input order), ``defensefinder_version`` and ``models``.
    """
    models = _models_dir()
    pairs = list(zip(input_data["sequences"], input_data["sequence_ids"], strict=True))
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for sequence, sequence_id in StatusCounter(logger, "Searching sequence %d/%d", pairs, total=len(pairs)):
            results.append(_run_one(sequence, sequence_id, input_data, models, Path(tmp)))
    return {"results": results, "defensefinder_version": _defensefinder_version(), "models": MODEL_PACKAGES}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker execution."""
    return run_defensefinder(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """CLI tool with no resident model, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"defensefinder: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
