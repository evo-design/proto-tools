"""CRISPRCasTyper standalone runner: runs the ``cctyper`` CLI per sequence and parses its tables.

Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>
"""

import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

from standalone_helpers import StatusCounter, get_logger

logger = get_logger(__name__)

# cctyper ends the run with a bare sys.exit() (status 0) when pyrodigal calls no genes.
_NO_GENES = "Pyrodigal-gv failed to predict any genes"


def _read_tsv(path: Path) -> list[dict[str, str]]:
    """Rows of a cctyper table; cctyper writes a table only when it has rows."""
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _as_list(value: str) -> list[Any]:
    """Parse a list-valued cell (``['a', 'b']``); a scalar cell becomes a one-item list."""
    if value.startswith("["):
        return list(ast.literal_eval(value))
    return [value]


def _int(value: Any) -> int:
    """An integer cell; pandas writes an int column as floats (``29.0``) when it holds a missing value."""
    return int(float(value))


def _strand(value: str) -> int | None:
    return None if value in ("", "NA", "nan") else _int(value)


def _read_spacers(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith(">")]


def _operons(out: Path, genes: dict[int, tuple[int, int, str]]) -> list[dict[str, Any]]:
    operons = []
    for name, putative in (("cas_operons.tab", False), ("cas_operons_putative.tab", True)):
        for row in _read_tsv(out / name):
            hits = zip(
                _as_list(row["Genes"]),
                _as_list(row["Positions"]),
                _as_list(row["E-values"]),
                _as_list(row["CoverageSeq"]),
                _as_list(row["CoverageHMM"]),
                strict=True,
            )
            operon_genes = []
            for hmm, pos, evalue, cov_seq, cov_hmm in hits:
                start, end, strand = genes[_int(pos)]
                operon_genes.append(
                    {
                        "hmm": hmm,
                        "gene_number": _int(pos),
                        "start": start,
                        "end": end,
                        "strand": strand,
                        "evalue": float(evalue),
                        "sequence_coverage": float(cov_seq),
                        "hmm_coverage": float(cov_hmm),
                    }
                )
            operons.append(
                {
                    "operon_id": row["Operon"],
                    "start": _int(row["Start"]),
                    "end": _int(row["End"]),
                    "prediction": row["Prediction"],
                    "best_types": [str(t) for t in _as_list(row["Best_type"])],
                    "best_score": float(row["Best_score"]),
                    "complete_interference": [str(c) for c in _as_list(row["Complete_Interference"])],
                    "complete_adaptation": [str(c) for c in _as_list(row["Complete_Adaptation"])],
                    "strand_interference": _strand(row["Strand_Interference"]),
                    "strand_adaptation": _strand(row["Strand_Adaptation"]),
                    "putative": putative,
                    "genes": operon_genes,
                }
            )
    return operons


def _loci(out: Path) -> list[dict[str, Any]]:
    loci = []
    for name, putative in (("CRISPR_Cas.tab", False), ("CRISPR_Cas_putative.tab", True)):
        for row in _read_tsv(out / name):
            start, end = _as_list(row["Operon_Pos"])
            loci.append(
                {
                    "operon_id": row["Operon"],
                    "start": _int(start),
                    "end": _int(end),
                    "prediction": row["Prediction"],
                    "crispr_ids": [str(c) for c in _as_list(row["CRISPRs"])],
                    "distances": [_int(d) for d in _as_list(row["Distances"])],
                    "prediction_cas": row["Prediction_Cas"],
                    "prediction_crisprs": [str(p) for p in _as_list(row["Prediction_CRISPRs"])],
                    "putative": putative,
                }
            )
    return loci


def _arrays(out: Path) -> list[dict[str, Any]]:
    return [
        {
            "crispr_id": row["CRISPR"],
            "start": _int(row["Start"]),
            "end": _int(row["End"]),
            "consensus_repeat": row["Consensus_repeat"],
            "num_repeats": _int(row["N_repeats"]),
            "repeat_length": float(row["Repeat_len"]),
            "spacer_length_mean": float(row["Spacer_len_avg"]),
            "repeat_identity": float(row["Repeat_identity"]),
            "spacer_identity": float(row["Spacer_identity"]),
            "spacer_length_sem": float(row["Spacer_len_sem"]),
            "trusted": row["Trusted"] == "True",
            "prediction": row["Prediction"],
            "subtype": row["Subtype"],
            "subtype_probability": float(row["Subtype_probability"]),
            "spacers": _read_spacers(out / "spacers" / f"{row['CRISPR']}.fa"),
        }
        for row in _read_tsv(out / "crisprs_all.tab")
    ]


def _command(fasta: Path, out: Path, input_data: dict[str, Any]) -> list[str]:
    num_threads = input_data["num_threads"] or len(os.sched_getaffinity(0))
    cmd = [
        str(Path(sys.executable).parent / "cctyper"),
        str(fasta),
        str(out),
        "--prodigal",
        input_data["prodigal_mode"],
        "--threads",
        str(num_threads),
        "--dist",
        str(input_data["max_gap_genes"]),
        "--overall_eval",
        str(input_data["evalue"]),
        "--overall_cov_seq",
        str(input_data["min_sequence_coverage"]),
        "--overall_cov_hmm",
        str(input_data["min_hmm_coverage"]),
        "--ccd",
        str(input_data["crispr_cas_distance"]),
        "--pred_prob",
        str(input_data["repeat_probability"]),
        "--minNR",
        str(input_data["min_repeats"]),
        # The bundled search, so a BLAST+ that happens to be on PATH cannot change the results.
        "--repeat_search_backend",
        "myers",
        "--simplelog",
        "--no_plot",
    ]
    if input_data["circular"]:
        cmd.append("--circular")
    return cmd


def _run_one(sequence: str, sequence_id: str, input_data: dict[str, Any], tmp: Path) -> dict[str, Any]:
    work = tmp / sequence_id
    work.mkdir()
    fasta = work / f"{sequence_id}.fna"
    fasta.write_text(f">{sequence_id}\n{sequence}\n")
    out = work / "out"
    # cctyper numbers arrays with a global counter while iterating a set of contig-name strings, so orphan-array
    # IDs (e.g. ``seq_0-16_3`` vs ``seq_0-16_4``) follow Python's hash randomization; a fixed seed makes them stable.
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    proc = subprocess.run(_command(fasta, out, input_data), capture_output=True, text=True, cwd=work, env=env)
    log = (proc.stderr + proc.stdout).splitlines()
    errors = [line for line in log if "ERROR:" in line or "CRITICAL:" in line]
    no_genes = any(_NO_GENES in line for line in errors)
    if proc.returncode != 0 or (errors and not no_genes):
        tail = " | ".join((errors or log)[-5:])
        raise RuntimeError(f"cctyper: {sequence_id} failed (exit {proc.returncode}): {tail}")
    if no_genes:
        logger.warning("cctyper: pyrodigal called no genes on %s, so no Cas or CRISPR search ran", sequence_id)
        return {"sequence_id": sequence_id, "num_genes": 0, "loci": [], "cas_operons": [], "crispr_arrays": []}

    genes = {
        _int(row["Pos"]): (_int(row["Start"]), _int(row["End"]), "+" if _int(row["Strand"]) == 1 else "-")
        for row in _read_tsv(out / "genes.tab")
    }
    return {
        "sequence_id": sequence_id,
        "num_genes": len(genes),
        "loci": _loci(out),
        "cas_operons": _operons(out, genes),
        "crispr_arrays": _arrays(out),
    }


def run_cctyper(input_data: dict[str, Any]) -> dict[str, Any]:
    """Run CRISPRCasTyper on each sequence of the request.

    Args:
        input_data: Request with ``sequences``, ``sequence_ids`` and the search settings.

    Returns:
        Dict with ``results`` (one per sequence, in input order), ``cctyper_version`` and
        ``repeat_search_backend``.
    """
    pairs = list(zip(input_data["sequences"], input_data["sequence_ids"], strict=True))
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for sequence, sequence_id in StatusCounter(logger, "Typing sequence %d/%d", pairs, total=len(pairs)):
            results.append(_run_one(sequence, sequence_id, input_data, Path(tmp)))
    return {"results": results, "cctyper_version": version("cctyper"), "repeat_search_backend": "myers"}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker execution."""
    return run_cctyper(input_dict)


def to_device(device: str) -> dict[str, Any]:
    """CLI tool with no resident model, so there is nothing to move."""
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}


def get_memory_stats() -> dict[str, Any]:
    """Report that this CPU tool has no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"cctyper: usage: python {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)
    with open(sys.argv[1]) as f:
        request = json.load(f)
    with open(sys.argv[2], "w") as f:
        json.dump(dispatch(request), f)
