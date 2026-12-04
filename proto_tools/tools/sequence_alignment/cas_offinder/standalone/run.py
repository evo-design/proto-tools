"""Cas-OFFinder standalone runner: writes the Cas-OFFinder job file, runs it on the OpenCL CPU device, parses hits.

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

_FASTA_SUFFIXES = (".fa", ".fasta", ".fna")


def _binary() -> str:
    return str(Path(sys.executable).parent / "cas-offinder")


def _patterns(guides: list[str], pam: str, pam_side: str) -> tuple[str, dict[str, str]]:
    """Return the search pattern line and a map from each query line's sequence to its guide."""
    spacer_mask, pam_mask = "N" * len(guides[0]), "N" * len(pam)
    if pam_side == "three_prime":
        return spacer_mask + pam, {guide + pam_mask: guide for guide in guides}
    return pam + spacer_mask, {pam_mask + guide: guide for guide in guides}


def _reference_dir(reference: Path, tmp_dir: Path) -> Path:
    """Cas-OFFinder reads a directory of FASTA files; link a single file into one."""
    if reference.is_dir():
        return reference
    if reference.suffix.lower() not in _FASTA_SUFFIXES:
        raise ValueError(f"cas_offinder: reference must be a .fa/.fasta/.fna file or a directory, got {reference.name}")
    ref_dir = tmp_dir / "reference"
    ref_dir.mkdir()
    (ref_dir / reference.name).symlink_to(reference)
    return ref_dir


def _parse_hits(text: str, query_to_guide: dict[str, str], site_length: int) -> dict[str, list[dict[str, Any]]]:
    """Parse Cas-OFFinder output rows: query, chromosome header, 0-based position, site, strand, mismatches."""
    hits: dict[str, list[dict[str, Any]]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 6:
            raise RuntimeError(f"cas_offinder: unexpected output row: {line!r}")
        query, header, position, site, strand, mismatches = fields
        start = int(position) + 1
        hits.setdefault(query_to_guide[query], []).append(
            {
                "chromosome": header.split()[0],
                "start": start,
                "end": start + site_length - 1,
                "strand": strand,
                "site_sequence": site,
                "mismatches": int(mismatches),
            }
        )
    return hits


def _site_order(site: dict[str, Any]) -> tuple[int, str, int, str]:
    return (site["mismatches"], site["chromosome"], site["start"], site["strand"])


def run_search(input_data: dict[str, Any]) -> dict[str, Any]:
    """Run Cas-OFFinder for all guides in one pass over the reference.

    Args:
        input_data: Request built by ``run_cas_offinder_search`` on the host side.

    Returns:
        Dict with ``results`` (one entry per guide, in input order) and ``cas_offinder_version``.
    """
    guides: list[str] = input_data["guides"]
    pattern, query_to_guide = _patterns(guides, input_data["pam"], input_data["pam_side"])
    num_threads = input_data["num_threads"] or len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ref_dir = _reference_dir(Path(input_data["reference_fasta"]), tmp_dir)
        job = tmp_dir / "job.txt"
        job.write_text(
            "\n".join([str(ref_dir), pattern, *(f"{q} {input_data['max_mismatches']}" for q in query_to_guide)]) + "\n"
        )
        out = tmp_dir / "hits.txt"
        env = {**os.environ, "POCL_MAX_PTHREAD_COUNT": str(num_threads), "POCL_CACHE_DIR": str(tmp_dir / "pocl")}
        vendors = Path(sys.prefix) / "etc" / "OpenCL" / "vendors"
        if vendors.is_dir():
            env["OCL_ICD_VENDORS"] = str(vendors)
        logger.update_status(f"Searching the reference for {len(guides)} guides")
        proc = subprocess.run([_binary(), str(job), "C", str(out)], capture_output=True, text=True, env=env)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(
                f"cas_offinder: cas-offinder failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
            )
        hits = _parse_hits(out.read_text(), query_to_guide, len(pattern))
    version = re.search(r"Cas-OFFinder v(\S+)", proc.stdout)
    return {
        "results": [{"guide": g, "sites": sorted(hits.get(g, []), key=_site_order)} for g in guides],
        "cas_offinder_version": version.group(1) if version else None,
    }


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
        print(f"cas_offinder: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
