"""proto_tools/tools/structure_prediction/prediction_job.py.

Helpers to build AlphaFold 3-format job JSON from a :class:`Complex` and its MSAs, and to parse
confidence outputs back into metrics.

AlphaFold 3 and every predictor on the ``colabfold`` backend (``cf-af3``) share this input
dialect: :func:`complex_to_af3_json` builds the chain entries and :func:`af3_msa_slots` assigns
each protein chain's unpaired and paired rows. AlphaFold 3 writes rows to files, while ``cf-af3``
takes them inline via :func:`colabfold_job` (with optional SMILES ligands). :func:`colabfold_metrics`
and :func:`colabfold_fold_metrics` parse ``confidences`` and ``summary`` JSON into plain metric
dicts that each toolkit maps to its own ``Metrics`` model.

Dialect spec: https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from proto_tools.entities.ligands import Fragment
from proto_tools.entities.msa import MSA
from proto_tools.tools.structure_prediction.msa_plan import SentMSA, af3_style_pairing, short_chain_reason
from proto_tools.tools.structure_prediction.shared_data_models import Chain, Complex, resolve_chain_ids

AF3JobJSON = dict[str, Any]


def complex_to_af3_json(
    sp_complex: Complex,
    name: str,
    seeds: list[int],
    *,
    ligand_smiles: bool = False,
) -> AF3JobJSON:
    """Build AlphaFold 3 input JSON for ``sp_complex`` without MSAs.

    Protein chains receive empty ``unpairedMsa``, ``pairedMsa``, and ``templates`` (required by
    AlphaFold 3 under ``--norun_data_pipeline``); RNA chains receive empty ``unpairedMsa``; DNA
    chains receive neither. Protein PTMs and nucleotide modifications are preserved.

    Args:
        sp_complex (Complex): Complex to predict.
        name (str): Job name.
        seeds (list[int]): ``modelSeeds`` values.
        ligand_smiles (bool): Allow raw SMILES when a ligand has no CCD code. When ``False``,
            every ligand must resolve to a CCD code.

    Returns:
        AF3JobJSON: AlphaFold 3 job dict.

    Raises:
        ValueError: If a ligand has no CCD code and ``ligand_smiles`` is ``False``.
    """
    job: AF3JobJSON = {"name": name, "modelSeeds": seeds, "dialect": "alphafold3", "version": 2, "sequences": []}
    chain_ids = resolve_chain_ids(sp_complex.chains)
    for idx, chain in enumerate(sp_complex.chains):
        if isinstance(chain, Fragment):
            if chain.ccd_code is not None:
                job["sequences"].append({"ligand": {"id": chain_ids[idx], "ccdCodes": [chain.ccd_code]}})
            elif ligand_smiles:
                job["sequences"].append({"ligand": {"id": chain_ids[idx], "smiles": chain.smiles}})
            else:
                raise ValueError(
                    f"Unable to map SMILES to CCD code: {chain.smiles}. "
                    "AlphaFold3 requires CCD codes for ligands. "
                    "Provide a known CCD code or a SMILES string that matches the CCD database."
                )
            continue

        mol_type = chain.entity_type
        entry: dict[str, Any] = {"id": chain_ids[idx], "sequence": chain.sequence}
        if mol_type == "protein":
            entry |= {"pairedMsa": "", "unpairedMsa": "", "templates": []}
        elif mol_type == "rna":
            entry["unpairedMsa"] = ""
        if chain.modifications:
            if mol_type == "protein":
                entry["modifications"] = [
                    {"ptmType": mod.modification_code, "ptmPosition": mod.position} for mod in chain.modifications
                ]
            else:
                entry["modifications"] = [
                    {"modificationType": mod.modification_code, "basePosition": mod.position}
                    for mod in chain.modifications
                ]
        job["sequences"].append({mol_type: entry})
    return job


@dataclass(frozen=True)
class AF3MSASlot:
    """Unpaired and paired MSA assignments for one protein chain in an AlphaFold 3 job.

    Attributes:
        chain_index (int): Index in ``Complex.chains``.
        entry (dict[str, Any]): Mutable ``protein`` entry dict in the job JSON.
        unpaired (MSA): Rows for ``unpairedMsa``.
        paired (MSA | None): Row-aligned rows for ``pairedMsa``, or ``None`` if unpaired.
        sent (SentMSA): Accounting record for MSA conditioning reports.
    """

    chain_index: int
    entry: dict[str, Any]
    unpaired: MSA
    paired: MSA | None
    sent: SentMSA


def af3_msa_slots(
    job: AF3JobJSON,
    sp_complex: Complex,
    per_chain_msas: dict[int, MSA],
    unpaired_per_chain: dict[int, MSA] | None,
    is_paired: bool,
    backend_name: str | None,
) -> list[AF3MSASlot]:
    """Assign unpaired and paired MSA rows to each protein chain in an AlphaFold 3 job.

    ``unpairedMsa`` receives each chain's deep unpaired MSA (from ``unpaired_per_chain`` if
    present, else ``per_chain_msas``). ``pairedMsa`` receives ``per_chain_msas`` when
    ``af3_style_pairing`` applies (at least two distinct protein sequences and two chains with
    paired rows). Chains with no rows are omitted.

    Args:
        job (AF3JobJSON): Job from :func:`complex_to_af3_json` for ``sp_complex``.
        sp_complex (Complex): Complex being folded.
        per_chain_msas (dict[int, MSA]): Paired MSAs when ``is_paired`` is True, else unpaired MSAs,
            keyed by chain index.
        unpaired_per_chain (dict[int, MSA] | None): Deep per-chain unpaired MSAs, or ``None``.
        is_paired (bool): Whether ``per_chain_msas`` are row-aligned across chains.
        backend_name (str | None): Predictor name used to annotate short-chain skip reasons, or
            ``None`` if the predictor featurizes short chains.

    Returns:
        list[AF3MSASlot]: One slot per protein chain that has rows, in chain order.
    """
    protein_chains = {
        i: chain
        for i, chain in enumerate(sp_complex.chains)
        if isinstance(chain, Chain) and chain.entity_type == "protein"
    }
    pairs = af3_style_pairing(
        (chain.sequence for chain in protein_chains.values()),
        sum(index in per_chain_msas for index in protein_chains),
        is_paired,
    )
    protein_entries = (s["protein"] for s in job["sequences"] if "protein" in s)
    slots: list[AF3MSASlot] = []
    for chain_idx, entry in zip(protein_chains, protein_entries, strict=True):
        msa = per_chain_msas.get(chain_idx)
        unpaired = (unpaired_per_chain or {}).get(chain_idx, msa)
        if unpaired is None:
            continue
        paired = msa if pairs else None
        sent = SentMSA(
            rows=len(paired) if paired is not None else len(unpaired),
            # Without a deep unpaired MSA the unpaired slot repeats the paired rows: no extra depth.
            unpaired_rows=len(unpaired) - 1 if paired is not None and unpaired is not msa else 0,
            paired=paired is not None,
            ignored_reason=short_chain_reason(protein_chains[chain_idx], backend_name) if backend_name else None,
        )
        slots.append(AF3MSASlot(chain_idx, entry, unpaired, paired, sent))
    return slots


@dataclass(frozen=True)
class InlineMSA:
    """Inline A3M alignment rows for one protein chain in a ``cf-af3`` job (query row first).

    Attributes:
        unpaired (Sequence[str]): Unpaired alignment rows.
        paired (Sequence[str] | None): Rows paired across chains by row index, or ``None``.
        header_prefix (str): Optional prefix prepended to numeric row headers (e.g. ``"UniRef"``
            for Chai-1's UniRef90 source detection).
    """

    unpaired: Sequence[str]
    paired: Sequence[str] | None = None
    header_prefix: str = ""


def a3m_text(rows: Sequence[str], prefix: str = "") -> str:
    """Format aligned rows as A3M text with numeric headers so ports pair by row position.

    Args:
        rows (Sequence[str]): Aligned sequences, query row first.
        prefix (str): Optional prefix prepended before each non-query row number.

    Returns:
        str: Formatted A3M string.
    """
    return "".join(f">{'query' if index == 0 else f'{prefix}{index}'}\n{row}\n" for index, row in enumerate(rows))


def set_inline_msa(entry: dict[str, Any], msa: InlineMSA) -> None:
    """Populate ``unpairedMsa`` (and ``pairedMsa`` if present) on a ``cf-af3`` protein entry.

    Args:
        entry (dict[str, Any]): Mutable ``protein`` entry dict.
        msa (InlineMSA): Alignment rows to serialize inline.
    """
    entry["unpairedMsa"] = a3m_text(msa.unpaired, msa.header_prefix)
    if msa.paired is not None:
        entry["pairedMsa"] = a3m_text(msa.paired, msa.header_prefix)


def inline_msa(unpaired: MSA, paired: MSA | None) -> InlineMSA:
    """Convert ``MSA`` objects into an :class:`InlineMSA` for a ``cf-af3`` job.

    Args:
        unpaired (MSA): Unpaired alignment.
        paired (MSA | None): Row-aligned paired alignment, or ``None``.

    Returns:
        InlineMSA: Extracted unpaired A3M rows and paired sequences.
    """
    return InlineMSA(
        unpaired=unpaired.to_a3m_string().split("\n")[1::2],
        paired=None if paired is None else list(paired.aligned_sequences),
    )


def colabfold_job(
    sp_complex: Complex,
    name: str,
    seeds: list[int],
    msas: Mapping[int, InlineMSA],
    *,
    ligand_smiles: bool = True,
) -> AF3JobJSON:
    """Build a ``cf-af3`` job dict with inline MSAs (chains absent from ``msas`` stay empty).

    Args:
        sp_complex (Complex): Complex to predict.
        name (str): Job name.
        seeds (list[int]): ``modelSeeds`` values.
        msas (Mapping[int, InlineMSA]): Per-chain alignments keyed by chain index.
        ligand_smiles (bool): Allow raw SMILES for ligands without a CCD code.

    Returns:
        AF3JobJSON: Job dict with inline alignments.
    """
    job = complex_to_af3_json(sp_complex, name, seeds, ligand_smiles=ligand_smiles)
    for index, sequence in enumerate(job["sequences"]):
        if index in msas:
            set_inline_msa(sequence["protein"], msas[index])
    return job


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float | None:
    """Return the weighted mean of ``values``, or None when every weight is zero."""
    total = weights.sum()
    return float((values * weights).sum() / total) if total > 0 else None


def colabfold_metrics(
    confidences: dict[str, Any], summary: dict[str, Any], ranking_score: float | None = None
) -> dict[str, Any]:
    """Parse ``cf-af3`` confidence and summary JSON into plain metrics.

    When ``--save-pde`` was passed, also computes contact-probability-weighted PDE aggregates:
    ``gpde`` (all pairs, Protenix definition), ``complex_pde`` (off-diagonal pairs), and
    ``complex_ipde`` (cross-chain pairs; 0.0 for monomers, Boltz-2 definitions). ``gpde`` and
    ``complex_pde`` are ``None`` if total contact weight is zero (e.g. a 1-residue input).

    Args:
        confidences (dict[str, Any]): Parsed ``<out>_confidences.json``.
        summary (dict[str, Any]): Parsed ``<out>_summary_confidences.json``.
        ranking_score (float | None): The sample's unrounded ranking score, as ``colabfold.fold``
            returns it. ``cf-af3`` writes the summary's copy with ``%.2f``, so that copy is only
            used when no unrounded score is available (a fold of one sample writes no CSV).

    Returns:
        dict[str, Any]: ``ptm``, ``iptm`` (None for monomers), ``ranking_score``, ``plddt`` (0-1),
            ``fraction_disordered``, ``has_clash``, ``chain_ptm``, ``chain_plddt`` (0-1),
            ``chain_pair_iptm``, ``pae`` (Angstroms), ``avg_pae``, plus ``gpde``, ``complex_pde``,
            and ``complex_ipde`` when PDE is present.
    """
    pae = np.asarray(confidences["pae"], dtype=np.float64)
    metrics: dict[str, Any] = {
        "ptm": float(summary["ptm"]),
        "iptm": float(summary["iptm"]) if summary.get("iptm") is not None else None,
        "ranking_score": float(summary["ranking_score"]) if ranking_score is None else float(ranking_score),
        # cf-af3 writes mean_plddt and chain_plddt on AlphaFold 3's 0-100 scale; proto-tools reports 0-1.
        "plddt": float(summary["mean_plddt"]) / 100.0,
        "fraction_disordered": float(summary["fraction_disordered"]),
        "has_clash": bool(summary["has_clash"]),
        "chain_ptm": [float(value) for value in summary["chain_ptm"]],
        "chain_plddt": [float(value) / 100.0 for value in summary["chain_plddt"]],
        "chain_pair_iptm": [[float(value) for value in row] for row in summary["chain_pair_iptm"]],
        "pae": confidences["pae"],
        "avg_pae": float(pae.mean()),
    }
    if "pde" not in confidences:
        return metrics
    pde = np.asarray(confidences["pde"], dtype=np.float64)
    contact = np.asarray(confidences["contact_probs"], dtype=np.float64)
    chains = np.asarray(confidences["token_chain_ids"])
    pair_weight = contact * (1.0 - np.eye(len(contact)))
    interface_weight = pair_weight * (chains[:, None] != chains[None, :])
    metrics["gpde"] = _weighted_mean(pde, contact)
    metrics["complex_pde"] = _weighted_mean(pde, pair_weight)
    metrics["complex_ipde"] = float((pde * interface_weight).sum() / (interface_weight.sum() + 1e-5))
    return metrics


def colabfold_fold_metrics(confidences: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """Parse ``cf-af2`` or ``cf-ef2`` confidence and summary JSON into plain metrics.

    These binaries emit a trimmed AlphaFold 3 summary without ``ranking_score``,
    ``fraction_disordered``, or ``has_clash``. Per-chain summary fields are omitted because CUDA
    and Metal builds populate them inconsistently and no toolkit on these binaries reports them.

    Args:
        confidences (dict[str, Any]): Parsed ``<out>_confidences.json``.
        summary (dict[str, Any]): Parsed ``<out>_summary_confidences.json``.

    Returns:
        dict[str, Any]: ``ptm``, ``iptm`` (None for monomers), ``plddt`` (0-1), ``pae``
            (Angstroms), and ``avg_pae``.
    """
    pae = np.asarray(confidences["pae"], dtype=np.float64)
    return {
        "ptm": float(summary["ptm"]),
        "iptm": float(summary["iptm"]) if summary.get("iptm") is not None else None,
        # Both ports write mean_plddt on AlphaFold 3's 0-100 scale; every toolkit here reports 0-1.
        "plddt": float(summary["mean_plddt"]) / 100.0,
        "pae": confidences["pae"],
        "avg_pae": float(pae.mean()),
    }
