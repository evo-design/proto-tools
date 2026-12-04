"""tRNAscan-SE standalone runner: runs tRNAscan-SE and parses its tabular, isotype and structure outputs.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from standalone_helpers import get_logger

logger = get_logger(__name__)

_MODE_FLAGS: dict[str, list[str]] = {
    "eukaryotic": ["-E"],
    "bacterial": ["-B"],
    "archaeal": ["-A"],
    "general": ["-G"],
    "mito_mammal": ["-M", "mammal"],
    "mito_vert": ["-M", "vert"],
    "organellar": ["-O"],
}
# Modes that run the isotype-specific models; tRNAscan-SE rejects -s in the others.
_ISOTYPE_MODES = ("eukaryotic", "bacterial", "archaeal")
_STRUCT_HEADER = re.compile(r"^(\S+)\.trna(\d+) \((\d+)-(\d+)\)")
_ANTICODON = re.compile(r"Anticodon: (\S+) at \d+-\d+ \((\d+)-(\d+)\)")


def _binary() -> str:
    return str(Path(sys.executable).parent / "tRNAscan-SE")


def _float_or_none(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _parse_table(text: str) -> list[dict[str, Any]]:
    """Parse the ``-o --detail`` table, skipping its header; isotype columns exist only in isotype modes."""
    rows = []
    for line in text.splitlines():
        fields = [f.strip() for f in line.split("\t")]
        if len(fields) < 9 or not fields[1].isdigit():
            continue
        has_isotype = len(fields) >= 11 and _float_or_none(fields[10]) is not None
        start, end = int(fields[2]), int(fields[3])
        intron_start, intron_end = int(fields[6]), int(fields[7])
        note_index = 11 if has_isotype else 9
        note = fields[note_index] if len(fields) > note_index and fields[note_index] else None
        rows.append(
            {
                "sequence_id": fields[0],
                "trna_number": int(fields[1]),
                "start": start,
                "end": end,
                "strand": "+" if start <= end else "-",
                "isotype": fields[4],
                "anticodon": fields[5],
                "intron_start": intron_start or None,
                "intron_end": intron_end or None,
                "score": float(fields[8]),
                "isotype_model": fields[9] if has_isotype else None,
                "isotype_model_score": float(fields[10]) if has_isotype else None,
                "note": note,
            }
        )
    return rows


def _parse_isotype_scores(text: str) -> dict[tuple[str, int], dict[str, float]]:
    """Parse the ``-s`` isotype-specific score table, keyed by (sequence ID, tRNA number)."""
    lines = [line.split("\t") for line in text.splitlines() if line.strip()]
    if not lines or lines[0][0].strip() != "tRNAscanID":
        return {}
    header = [h.strip() for h in lines[0]]
    scores = {}
    for fields in lines[1:]:
        seq_id, _, number = fields[0].strip().rpartition(".trna")
        values = {}
        for name, value in zip(header[2:], fields[2:], strict=False):
            score = _float_or_none(value.strip())
            if score is not None and score > -999:
                values[name] = score
        scores[(seq_id, int(number))] = values
    return scores


def _parse_structures(text: str) -> dict[tuple[str, int], dict[str, Any]]:
    """Parse the ``-f`` structure file: sequence, bracket structure and anticodon coordinates."""
    structures: dict[tuple[str, int], dict[str, Any]] = {}
    key: tuple[str, int] | None = None
    for line in text.splitlines():
        header = _STRUCT_HEADER.match(line)
        if header:
            key = (header.group(1), int(header.group(2)))
            structures[key] = {
                "sequence": "",
                "secondary_structure": "",
                "anticodon_start": None,
                "anticodon_end": None,
            }
            continue
        if key is None:
            continue
        anticodon = _ANTICODON.search(line)
        if anticodon:
            structures[key]["anticodon_start"] = int(anticodon.group(2))
            structures[key]["anticodon_end"] = int(anticodon.group(3))
        elif line.startswith("Seq: "):
            structures[key]["sequence"] = line[5:].strip()
        elif line.startswith("Str: "):
            structures[key]["secondary_structure"] = line[5:].strip()
    return structures


def _version() -> str | None:
    proc = subprocess.run([_binary(), "-h"], capture_output=True, text=True)
    match = re.search(r"tRNAscan-SE (\d[\w.]*)", proc.stdout + proc.stderr)
    return match.group(1) if match else None


def run_scan(input_data: dict[str, Any]) -> dict[str, Any]:
    """Run tRNAscan-SE on the request's sequences.

    Args:
        input_data: Request built by ``run_trnascan_se_scan`` on the host side.

    Returns:
        Dict with ``results`` (one entry per sequence, in input order) and ``trnascan_se_version``.
    """
    sequence_ids: list[str] = input_data["sequence_ids"]
    num_threads = input_data["num_threads"] or len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fasta = tmp_dir / "query.fa"
        fasta.write_text(
            "".join(f">{sid}\n{seq}\n" for sid, seq in zip(sequence_ids, input_data["sequences"], strict=True))
        )
        table, isotypes, structs = tmp_dir / "out.txt", tmp_dir / "iso.txt", tmp_dir / "struct.txt"
        cmd = [_binary(), *_MODE_FLAGS[input_data["search_mode"]], "-q", "-Q", "--detail"]
        cmd += ["-X", str(input_data["score_threshold"]), "--thread", str(num_threads)]
        cmd += ["-o", str(table), "-f", str(structs)]
        if input_data["search_mode"] in _ISOTYPE_MODES:
            cmd += ["-s", str(isotypes)]
        if not input_data["pseudogene_check"]:
            cmd.append("-D")
        if input_data["max_sensitivity"]:
            cmd.append("--max")
        cmd.append(str(fasta))
        logger.update_status(f"Scanning {len(sequence_ids)} sequences for tRNAs")
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_dir, env={**os.environ, "TMPDIR": tmp})
        if proc.returncode != 0:
            raise RuntimeError(f"trnascan_se: tRNAscan-SE failed (exit {proc.returncode}): {proc.stderr.strip()}")
        rows = _parse_table(table.read_text()) if table.exists() else []
        scores = _parse_isotype_scores(isotypes.read_text()) if isotypes.exists() else {}
        structures = _parse_structures(structs.read_text()) if structs.exists() else {}

    by_sequence: dict[str, list[dict[str, Any]]] = {sid: [] for sid in sequence_ids}
    for row in rows:
        key = (row["sequence_id"], row["trna_number"])
        row.update(structures.get(key, {}))
        row["isotype_scores"] = scores.get(key, {})
        by_sequence[row.pop("sequence_id")].append(row)
    results = [{"sequence_id": sid, "trnas": by_sequence[sid]} for sid in sequence_ids]
    return {"results": results, "trnascan_se_version": _version()}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker execution."""
    return run_scan(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """CLI tool with no resident model, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"trnascan_se: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
