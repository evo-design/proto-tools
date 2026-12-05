"""antiSMASH standalone runner: runs the ``antismash`` CLI on a multi-record FASTA and parses its JSON.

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

# Biopython location strings in antiSMASH's JSON: "[start:end](strand)", 0-based half-open,
# compound locations as "join{[a:b](+), [c:d](+)}".
_LOCATION_PART = re.compile(r"\[<?(\d+):>?(\d+)\]\(([+-])\)")
_KCB_MODULE = "antismash.modules.clusterblast"


def _antismash() -> str:
    return str(Path(sys.executable).parent / "antismash")


def _span(location: str) -> tuple[int, int, str]:
    """Return the 1-indexed inclusive (start, end, strand) covering a feature location string."""
    parts = _LOCATION_PART.findall(location)
    if not parts:
        raise ValueError(f"antismash: unparseable feature location {location!r}")
    start = min(int(p[0]) for p in parts) + 1
    end = max(int(p[1]) for p in parts)
    return start, end, parts[0][2]


def _locus_tag(qualifiers: dict[str, Any], batch_prefix: str, record_id: str) -> str:
    """Rename antiSMASH's batch-position tag ``ctg<k>_<n>`` to ``<record_id>_<n>``."""
    tag = qualifiers["locus_tag"][0]
    return f"{record_id}_{tag[len(batch_prefix) :]}" if tag.startswith(batch_prefix) else tag


def _known_cluster_hits(record: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """Map region number to its KnownClusterBlast ranking (best first)."""
    known = record.get("modules", {}).get(_KCB_MODULE, {}).get("knowncluster", {})
    hits: dict[int, list[dict[str, Any]]] = {}
    for region_result in known.get("results", []):
        hits[int(region_result["region_number"])] = [
            {
                "accession": cluster["accession"],
                "description": cluster["description"],
                "cluster_type": cluster["cluster_type"],
                "similarity": int(score["similarity"]),
            }
            for cluster, score in region_result["ranking"]
        ]
    return hits


def _parse_record(record: dict[str, Any], index: int) -> dict[str, Any]:
    """Parse the ``index``-th (1-based) record; antiSMASH names its prodigal genes ``ctg<index>_<n>``."""
    batch_prefix = f"ctg{index}_"
    features = record["features"]
    cds = [f for f in features if f["type"] == "CDS"]
    region_features = [f for f in features if f["type"] == "region"]
    known_hits = _known_cluster_hits(record)
    regions = []
    for number, (area, feature) in enumerate(zip(record["areas"], region_features, strict=True), start=1):
        qualifiers = feature["qualifiers"]
        assert int(qualifiers["region_number"][0]) == number, (qualifiers, number)
        start, end = int(area["start"]) + 1, int(area["end"])
        core_genes = []
        for gene in cds:
            g_start, g_end, strand = _span(gene["location"])
            gq = gene["qualifiers"]
            if g_start >= start and g_end <= end and "biosynthetic" in gq.get("gene_kind", []):
                core_genes.append(
                    {
                        "locus_tag": _locus_tag(gq, batch_prefix, record["id"]),
                        "start": g_start,
                        "end": g_end,
                        "strand": strand,
                        "functions": gq.get("gene_functions", []),
                    }
                )
        protoclusters = [
            {
                "product": proto["product"],
                "category": proto["category"],
                "start": int(proto["start"]) + 1,
                "end": int(proto["end"]),
                "core_start": int(proto["core_start"]) + 1,
                "core_end": int(proto["core_end"]),
            }
            for _, proto in sorted(area["protoclusters"].items(), key=lambda kv: int(kv[0]))
        ]
        regions.append(
            {
                "region_number": number,
                "start": start,
                "end": end,
                "products": list(area["products"]),
                "contig_edge": qualifiers.get("contig_edge", ["False"])[0] == "True",
                "protoclusters": protoclusters,
                "core_genes": core_genes,
                "known_cluster_hits": known_hits.get(number, []),
            }
        )
    return {"sequence_id": record["id"], "num_genes": len(cds), "regions": regions}


def run_antismash(input_data: dict[str, Any]) -> dict[str, Any]:
    """Run antiSMASH on all sequences of the request in one call.

    Args:
        input_data: Request with ``sequences``, ``sequence_ids``, ``database`` and the run settings.

    Returns:
        Dict with ``results`` (one per sequence, in input order) and ``antismash_version``.
    """
    ids = input_data["sequence_ids"]
    num_threads = input_data["num_threads"] or len(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        fasta = work / "query.fasta"
        fasta.write_text("".join(f">{i}\n{s}\n" for i, s in zip(ids, input_data["sequences"], strict=True)))
        cmd = [
            _antismash(),
            "--minimal",
            "--taxon",
            "bacteria",
            "--genefinding-tool",
            "prodigal",
            "--hmmdetection-strictness",
            input_data["strictness"],
            "--cpus",
            str(num_threads),
            "--databases",
            input_data["database"],
            "--output-dir",
            str(work / "out"),
            "--output-basename",
            "query",
            "--no-zip-output",
        ]
        if input_data["known_cluster_blast"]:
            cmd.append("--cb-knownclusters")
        cmd.append(str(fasta))
        env = {**os.environ, "MPLCONFIGDIR": str(work / "mpl")}
        logger.info("Running antiSMASH on %d records with %d CPUs", len(ids), num_threads)
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=work, env=env)
        if proc.returncode != 0:
            tail = " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
            raise RuntimeError(f"antismash: run failed (exit {proc.returncode}): {tail}")
        data = json.loads((work / "out" / "query.json").read_text())
    by_id = {record["id"]: _parse_record(record, k) for k, record in enumerate(data["records"], start=1)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise RuntimeError(f"antismash: no result for records {missing}")
    return {"results": [by_id[i] for i in ids], "antismash_version": data.get("version")}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker execution."""
    return run_antismash(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """CLI tool with no resident model, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"antismash: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
