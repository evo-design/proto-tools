"""TransTermHP standalone runner for ToolInstance venv execution.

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

# "  TERM 1    57 - 75    + T   100  -8.8 -5.75342 | opp_overlap 57"
_TERM_LINE = re.compile(r"^\s*TERM\s+\d+\s+(\d+)\s+-\s+(\d+)\s+([+-])\s+\S+\s+(\d+)\s+(\S+)\s+(\S+)\s*\|\s*(.*)$")
_SEQUENCE_HEADER = re.compile(r"^SEQUENCE\s+(\S+)")


# =============================================================================
# Implementation
# =============================================================================
def _parse_term_sequence(line: str) -> dict[str, str]:
    """Split TransTermHP's sequence line: left flank, centred 'stem loop stem', right flank.

    The line is "  " + left flank + " " + hairpin centred in 45 columns + " " + right flank, and
    either flank is empty at a sequence end, so it is split on the outer separators rather than on
    whitespace runs.
    """
    body = line[2:].rstrip("\n")
    left_flank, rest = body.split(" ", 1)
    middle, right_flank = rest.rsplit(" ", 1)
    parts = middle.split()
    if len(parts) != 3:
        raise ValueError(f"transtermhp: unexpected terminator sequence line {line!r}")
    left_stem, loop, right_stem = parts
    return {
        "left_flank": left_flank,
        "left_stem": left_stem,
        "loop": loop,
        "right_stem": right_stem,
        "right_flank": right_flank,
    }


def _parse_output(stdout: str) -> dict[str, list[dict[str, Any]]]:
    """Group TERM entries by the SEQUENCE block they appear in."""
    calls: dict[str, list[dict[str, Any]]] = {}
    current: str | None = None
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        header = _SEQUENCE_HEADER.match(line)
        if header:
            current = header.group(1)
            calls.setdefault(current, [])
            continue
        term = _TERM_LINE.match(line)
        if not term:
            continue
        if current is None:
            raise ValueError("transtermhp: TERM line before any SEQUENCE header")
        first, second, strand, conf, hp, tail, notes = term.groups()
        record: dict[str, Any] = {
            "start": min(int(first), int(second)),
            "end": max(int(first), int(second)),
            "strand": strand,
            "confidence": int(conf),
            "hairpin_score": float(hp),
            "tail_score": float(tail),
            "notes": notes.strip(),
        }
        record.update(_parse_term_sequence(lines[i + 1]))
        calls[current].append(record)
    return calls


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Run TransTermHP once over all sequences and return calls per sequence, in input order."""
    sequences = input_dict["sequences"]
    sequence_ids = input_dict["sequence_ids"]
    min_conf = int(input_dict["config"]["min_confidence"])

    bin_dir = Path(sys.executable).parent
    transterm = bin_dir / "transterm"
    expterm = bin_dir.parent / "data" / "expterm.dat"
    if not expterm.is_file():
        raise FileNotFoundError(f"transtermhp: background file not found at {expterm}")

    with tempfile.TemporaryDirectory() as tmp:
        fasta = Path(tmp) / "input.fasta"
        coords = Path(tmp) / "fake.coords"
        fasta.write_text("".join(f">{sid}\n{seq}\n" for sid, seq in zip(sequence_ids, sequences, strict=True)))
        # USAGE.txt section 10: flank each sequence with two tiny pseudo-genes. The second is on the
        # minus strand (end < start) so the pair is tail-to-tail and both strands are in context.
        coords.write_text(
            "".join(
                f"fakegene1_{sid} 1 2 {sid}\nfakegene2_{sid} {len(seq)} {len(seq) - 1} {sid}\n"
                for sid, seq in zip(sequence_ids, sequences, strict=True)
            )
        )
        logger.update_status("Scanning for terminators")
        proc = subprocess.run(
            [str(transterm), "-p", str(expterm), f"--min-conf={min_conf}", str(fasta), str(coords)],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"transtermhp: transterm exited {proc.returncode}: {proc.stderr.strip()}")

    calls = _parse_output(proc.stdout)
    return {"results": [{"sequence_id": sid, "terminators": calls.get(sid, [])} for sid in sequence_ids]}


# =============================================================================
# Device protocol (CPU-only tool)
# =============================================================================
def to_device(device: str) -> dict[str, Any]:
    """No-op for CPU tools; workers unload between calls."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """TransTermHP runs on CPU, so there is no GPU memory to report."""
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
