"""pLannotate standalone runner: annotates sequences against the provisioned database bundle.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

from standalone_helpers import get_logger, require_weights_dir

logger = get_logger(__name__)


def _database_yaml(db_root: Path, tmp_dir: Path) -> Path:
    """Write pLannotate's builtin source config with every database pointed at ``db_root``."""
    import yaml
    from plannotate import _package_data  # type: ignore[import-not-found]
    from plannotate._tools import methods  # type: ignore[import-not-found]

    with open(_package_data.get_yaml_path()) as handle:
        sources = yaml.safe_load(handle)
    for source in sources.values():
        directory = methods.database_directory(source["method"])
        if directory is not None:
            source["location"] = str(db_root / directory)
    path = tmp_dir / "databases.yml"
    with open(path, "w") as handle:
        yaml.safe_dump(sources, handle)
    return path


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _features(df: Any, length: int, linear: bool) -> list[dict[str, Any]]:
    """Convert one pLannotate annotation table into feature dicts with 1-indexed coordinates.

    pLannotate reports ``qstart`` 0-indexed and ``qend`` exclusive; on a circular
    sequence searched as a doubled copy either may exceed the length, so both wrap.
    """
    features = []
    for row in df.to_dict("records"):
        start, end = int(row["qstart"]) + 1, int(row["qend"])
        if not linear:
            start = (start - 1) % length + 1
            end = (end - 1) % length + 1
        features.append(
            {
                "name": _text(row["name"]),
                "feature_id": _text(row["sseqid"]),
                "type": _text(row["type"]),
                "description": _text(row["blurb"]),
                "database": _text(row["db"]),
                "start": start,
                "end": end,
                "strand": "-" if int(row["sframe"]) < 0 else "+",
                "percent_identity": float(row["pident"]),
                "percent_match": float(row["percmatch"]),
                "fragment": bool(row["fragment"]),
                "evalue": float(row["evalue"]),
            }
        )
    return features


def run_annotate(input_data: dict[str, Any]) -> dict[str, Any]:
    """Annotate the request's sequences with pLannotate.

    Args:
        input_data: Request with sequences, sequence_ids, linear, detailed, fast, num_threads.

    Returns:
        Dict with ``results`` (one entry per sequence, in input order) and version info.
    """
    import plannotate
    from plannotate.annotate import annotate_batch  # type: ignore[import-not-found]

    db_root = Path(require_weights_dir("plannotate"))
    manifest = json.loads((db_root / "database-manifest.json").read_text())
    sequence_ids: list[str] = input_data["sequence_ids"]
    sequences: list[str] = input_data["sequences"]
    linear = bool(input_data["linear"])

    with tempfile.TemporaryDirectory() as tmp:
        yaml_file = _database_yaml(db_root, Path(tmp))
        logger.update_status(f"Annotating {len(sequences)} sequences")
        tables = annotate_batch(
            dict(zip(sequence_ids, sequences, strict=True)),
            yaml_file=yaml_file,
            linear=linear,
            is_detailed=bool(input_data["detailed"]),
            cores=int(input_data["num_threads"]),
            fast=bool(input_data["fast"]),
        )
    results = [
        {"sequence_id": sid, "features": _features(tables[sid], len(seq), linear)}
        for sid, seq in zip(sequence_ids, sequences, strict=True)
    ]
    return {
        "results": results,
        "plannotate_version": plannotate.__version__,
        "database_version": manifest.get("database_version"),
    }


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker execution."""
    return run_annotate(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """CLI-backed tool with no resident model, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"plannotate: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
