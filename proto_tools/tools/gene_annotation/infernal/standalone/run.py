"""Infernal standalone runner: runs cmscan or cmsearch and parses the ``--tblout`` table.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from standalone_helpers import get_logger, resolve_weights_dir

logger = get_logger(__name__)

# Bundled databases provisioned by setup.sh, relative to the infernal weights directory.
_BUNDLED_CM_DATABASES = {"rfam": "Rfam.cm"}
_PRESS_SUFFIXES = (".i1f", ".i1i", ".i1m", ".i1p")
_CUTOFF_FLAGS = {"gathering": "--cut_ga", "noise": "--cut_nc", "trusted": "--cut_tc"}
_STRAND_FLAGS: dict[str, list[str]] = {"both": [], "top": ["--toponly"], "bottom": ["--bottomonly"]}


def _binary(name: str) -> str:
    return str(Path(sys.executable).parent / name)


def _resolve_cm_database(name_or_path: str) -> Path:
    """Map a bundled name to its file under the weights directory, or return the given path."""
    if name_or_path in _BUNDLED_CM_DATABASES:
        weights_dir = resolve_weights_dir("infernal")
        if not weights_dir:
            raise RuntimeError("infernal: no weights directory resolved for the bundled CM database")
        path = Path(weights_dir) / _BUNDLED_CM_DATABASES[name_or_path]
        if not path.is_file():
            raise FileNotFoundError(f"infernal: bundled database {name_or_path!r} missing at {path}; rebuild the env")
        return path
    path = Path(name_or_path)
    if not path.is_file():
        raise FileNotFoundError(f"infernal: CM file not found: {path}")
    return path


def _pressed_database(cm_path: Path, tmp_dir: Path) -> Path:
    """Return a cmpress-ed copy of ``cm_path``, pressing a symlink in ``tmp_dir`` when needed."""
    if all(Path(f"{cm_path}{suffix}").is_file() for suffix in _PRESS_SUFFIXES):
        return cm_path
    logger.update_status("Pressing CM database")
    link = tmp_dir / cm_path.name
    link.symlink_to(cm_path.resolve())
    proc = subprocess.run([_binary("cmpress"), str(link)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"infernal: cmpress failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return link


def _search_flags(input_data: dict[str, Any]) -> list[str]:
    """Translate the request's thresholds and pipeline options into Infernal flags."""
    flags: list[str] = []
    if input_data["bit_cutoffs"] is not None:
        flags.append(_CUTOFF_FLAGS[input_data["bit_cutoffs"]])
    elif input_data["score_threshold"] is not None:
        flags += ["-T", str(input_data["score_threshold"])]
    else:
        flags += ["-E", str(input_data["evalue_threshold"])]
    if input_data["bit_cutoffs"] is None:
        flags += ["--incE", str(input_data["inclusion_evalue_threshold"])]
    if input_data["pipeline"] != "default":
        flags.append(f"--{input_data['pipeline']}")
    if input_data["nohmmonly"]:
        flags.append("--nohmmonly")
    flags += _STRAND_FLAGS[input_data["strand"]]
    if input_data["z_value"] is not None:
        flags += ["-Z", str(input_data["z_value"])]
    num_threads = input_data["num_threads"] or len(os.sched_getaffinity(0))
    flags += ["--cpu", str(num_threads)]
    return flags


def _parse_tblout(text: str, operation: str) -> list[dict[str, Any]]:
    """Parse ``--tblout`` (format 1) rows into hit dicts.

    cmscan rows name the model as the target and the sequence as the query;
    cmsearch rows are the other way round.
    """
    hits = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split(maxsplit=17)
        if len(fields) < 17:
            raise RuntimeError(f"infernal: unexpected tblout row: {line!r}")
        if operation == "cmscan":
            model_name, model_acc, seq_id = fields[0], fields[1], fields[2]
        else:
            seq_id, model_name, model_acc = fields[0], fields[2], fields[3]
        description = fields[17].strip() if len(fields) > 17 else "-"
        hits.append(
            {
                "model_name": model_name,
                "model_accession": None if model_acc == "-" else model_acc,
                "sequence_id": seq_id,
                "model_from": int(fields[5]),
                "model_to": int(fields[6]),
                "seq_from": int(fields[7]),
                "seq_to": int(fields[8]),
                "strand": fields[9],
                "truncated": fields[10],
                "pipeline_pass": int(fields[11]),
                "gc": float(fields[12]),
                "bias": float(fields[13]),
                "score": float(fields[14]),
                "evalue": float(fields[15]),
                "included": fields[16] == "!",
                "description": None if description == "-" else description,
            }
        )
    return hits


def _infernal_version() -> str | None:
    proc = subprocess.run([_binary("cmscan"), "-h"], capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("# INFERNAL"):
            return line.split()[2]
    return None


def _hit_order(hit: dict[str, Any]) -> tuple[float, float]:
    """Sort key: lowest E-value first, then highest bit score."""
    return (float(hit["evalue"]), -float(hit["score"]))


def run_search(input_data: dict[str, Any]) -> dict[str, Any]:
    """Run cmscan or cmsearch on the request's sequences.

    Args:
        input_data: Request built by ``build_dispatch_payload`` on the host side.

    Returns:
        Dict with ``results`` (one entry per sequence, in input order) and ``infernal_version``.
    """
    operation = input_data["operation"]
    if operation not in ("cmscan", "cmsearch"):
        raise ValueError(f"infernal: unknown operation {operation!r}")
    sequence_ids: list[str] = input_data["sequence_ids"]
    cm_path = _resolve_cm_database(input_data["cm_database"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fasta = tmp_dir / "query.fa"
        fasta.write_text(
            "".join(f">{sid}\n{seq}\n" for sid, seq in zip(sequence_ids, input_data["sequences"], strict=True))
        )
        tblout = tmp_dir / "hits.tbl"
        if operation == "cmscan":
            db = _pressed_database(cm_path, tmp_dir)
            positional = [str(db), str(fasta)]
        else:
            positional = [str(cm_path), str(fasta)]
        cmd = [_binary(operation), "--tblout", str(tblout), "--noali", "-o", os.devnull]
        cmd += _search_flags(input_data) + positional
        logger.update_status(f"Running {operation} on {len(sequence_ids)} sequences")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"infernal: {operation} failed (exit {proc.returncode}): {proc.stderr.strip()}")
        hits = _parse_tblout(tblout.read_text(), operation)

    by_sequence: dict[str, list[dict[str, Any]]] = {sid: [] for sid in sequence_ids}
    for hit in hits:
        by_sequence[hit["sequence_id"]].append(hit)
    results: list[dict[str, Any]] = [
        {"sequence_id": sid, "hits": sorted(by_sequence[sid], key=_hit_order)} for sid in sequence_ids
    ]
    return {"results": results, "infernal_version": _infernal_version()}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker execution."""
    return run_search(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """CLI tool with no resident model, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"infernal: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
