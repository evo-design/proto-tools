"""proto_tools/tools/structure_prediction/prediction_job.py.

Build the job file a structure predictor's worker reads from a :class:`Complex` and its MSAs, and
read the worker's confidence output back into metrics.

Several predictors read one job format, AlphaFold 3's input JSON (the ``alphafold3`` dialect):
AlphaFold 3 itself, and every predictor on the ``colabfold`` backend, whose worker folds on
``cf-af3`` (see ``standalone_helpers/colabfold.py``). They share the chain entries
(:func:`complex_to_af3_json`) and the choice of which rows go in each protein chain's unpaired and
paired slots (:func:`af3_msa_slots`); each one then attaches those rows its own way. AlphaFold 3
reads them from files. ``cf-af3`` takes them inline and never searches for an alignment itself, so
:func:`colabfold_job` builds its job with the rows the predictor chose for each chain and ligands
allowed by SMILES. :func:`colabfold_metrics` reads the worker's ``confidences`` and ``summary``
into plain metrics, including the predicted-distance-error aggregates Boltz-2 and Protenix report.
Each toolkit maps these onto its own ``Metrics`` class.

The dialect is documented at https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md.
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
    """Build the AlphaFold 3 input JSON for a complex, without MSAs.

    Protein chains get empty ``unpairedMsa``, ``pairedMsa`` and ``templates`` (AlphaFold 3 with
    ``--norun_data_pipeline`` requires them set), RNA chains an empty ``unpairedMsa``, and DNA
    chains neither. Protein PTMs and nucleotide modifications carry over.

    Args:
        sp_complex (Complex): Complex to predict.
        name (str): The job's name.
        seeds (list[int]): ``modelSeeds``.
        ligand_smiles (bool): Whether a ligand with no CCD code may be given by its SMILES. When
            ``False``, every ligand needs a CCD code, as AlphaFold 3 requires.

    Returns:
        AF3JobJSON: The job.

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
    """The rows one protein chain's AlphaFold 3 entry receives.

    Attributes:
        chain_index (int): The chain's position in ``Complex.chains``.
        entry (dict[str, Any]): The chain's ``protein`` entry in the job, to attach the rows to.
        unpaired (MSA): Rows for the ``unpairedMsa`` slot.
        paired (MSA | None): Row-aligned rows for the ``pairedMsa`` slot, or None when the complex
            does not pair.
        sent (SentMSA): What the chain was sent, for MSA reporting.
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
    """Choose each protein chain's unpaired and paired rows for an AlphaFold 3 job.

    ``unpairedMsa`` gets each chain's deep unpaired MSA (``unpaired_per_chain`` when available,
    else its primary MSA). ``pairedMsa`` gets the row-aligned paired MSA (``per_chain``) when the
    complex pairs at all (``af3_style_pairing``: two or more distinct protein sequences, two or
    more chains with paired rows). A chain with no rows gets no slot.

    Args:
        job (AF3JobJSON): A job from :func:`complex_to_af3_json` for ``sp_complex``.
        sp_complex (Complex): The complex.
        per_chain_msas (dict[int, MSA]): Paired (row-aligned) MSAs when ``is_paired``, else the
            unpaired MSAs, keyed by chain index.
        unpaired_per_chain (dict[int, MSA] | None): Each chain's deep unpaired MSA, or None to use
            ``per_chain_msas``.
        is_paired (bool): Whether ``per_chain_msas`` are row-aligned across chains.
        backend_name (str | None): The predictor's name, for the reason a short chain's rows
            are unused, or None where the predictor featurises them.

    Returns:
        list[AF3MSASlot]: One slot per protein chain with rows, in chain order.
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
    """One protein chain's alignment rows for a ``cf-af3`` job, as aligned A3M rows with the query first.

    Attributes:
        unpaired (Sequence[str]): Rows that never pair across chains.
        paired (Sequence[str] | None): Rows ``cf-af3`` pairs across chains by position (row ``i``
            with every other chain's row ``i``), or None when the chain does not pair.
        header_prefix (str): Put before each row number in its header. Chai-1 reads a row whose
            header starts with ``UniRef`` as from UniRef90.
    """

    unpaired: Sequence[str]
    paired: Sequence[str] | None = None
    header_prefix: str = ""


def a3m_text(rows: Sequence[str], prefix: str = "") -> str:
    """Return rows as A3M text, for a job's inline slot or for an ``--a3m`` file.

    Headers are row numbers, so a port pairs the chains by position, never by species.

    Args:
        rows (Sequence[str]): Aligned rows, the query first.
        prefix (str): Put before each row number in its header.

    Returns:
        str: The A3M text.
    """
    return "".join(f">{'query' if index == 0 else f'{prefix}{index}'}\n{row}\n" for index, row in enumerate(rows))


def set_inline_msa(entry: dict[str, Any], msa: InlineMSA) -> None:
    """Write a protein chain's rows inline into its entry of a ``cf-af3`` job.

    Args:
        entry (dict[str, Any]): The chain's ``protein`` entry.
        msa (InlineMSA): The chain's rows.
    """
    entry["unpairedMsa"] = a3m_text(msa.unpaired, msa.header_prefix)
    if msa.paired is not None:
        entry["pairedMsa"] = a3m_text(msa.paired, msa.header_prefix)


def inline_msa(unpaired: MSA, paired: MSA | None) -> InlineMSA:
    """Return a chain's alignments as the rows of a ``cf-af3`` job.

    Args:
        unpaired (MSA): The chain's unpaired alignment.
        paired (MSA | None): Its alignment paired by row across chains, or None when it does not pair.

    Returns:
        InlineMSA: The unpaired rows as A3M rows, and the paired rows as aligned.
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
    """Build the ``cf-af3`` job for a complex.

    A protein chain absent from ``msas`` keeps empty alignments and folds from its sequence alone.

    Args:
        sp_complex (Complex): Complex to predict.
        name (str): The job's name.
        seeds (list[int]): ``modelSeeds``.
        msas (Mapping[int, InlineMSA]): Each protein chain's rows, keyed by chain index.
        ligand_smiles (bool): Whether a ligand with no CCD code may be given by its SMILES.

    Returns:
        AF3JobJSON: The job, with every alignment inline.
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


def colabfold_metrics(confidences: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """Read a ``cf-af3`` fold's confidences into metrics.

    The PDE aggregates are present when the fold ran with ``--save-pde``. Each is a mean of the
    predicted distance error over token pairs, weighted by ``cf-af3``'s contact probabilities:

    - ``gpde`` over all pairs, as Protenix defines it.
    - ``complex_pde`` over all pairs but a token with itself, and ``complex_ipde`` over pairs in
      different chains (0.0 for a single chain), as Boltz-2 defines them.

    ``gpde`` and ``complex_pde`` are None when no pair has any contact probability, as in a fold of
    one residue, where both definitions divide zero by zero.

    Args:
        confidences (dict[str, Any]): The parsed ``<out>_confidences.json``.
        summary (dict[str, Any]): The parsed ``<out>_summary_confidences.json``.

    Returns:
        dict[str, Any]: ``ptm``, ``iptm`` (None for a single chain), ``ranking_score``,
            ``plddt`` (0-100), ``fraction_disordered``, ``has_clash``, ``chains_ptm``,
            ``chains_plddt``, ``pair_chains_iptm``, ``pae`` (token x token, Angstroms),
            ``avg_pae``, and with PDE ``gpde``, ``complex_pde`` and ``complex_ipde``.
    """
    pae = np.asarray(confidences["pae"], dtype=np.float64)
    metrics: dict[str, Any] = {
        "ptm": float(summary["ptm"]),
        "iptm": float(summary["iptm"]) if summary.get("iptm") is not None else None,
        "ranking_score": float(summary["ranking_score"]),
        "plddt": float(summary["mean_plddt"]),
        "fraction_disordered": float(summary["fraction_disordered"]),
        "has_clash": bool(summary["has_clash"]),
        "chains_ptm": [float(value) for value in summary["chain_ptm"]],
        "chains_plddt": [float(value) for value in summary["chain_plddt"]],
        "pair_chains_iptm": [[float(value) for value in row] for row in summary["chain_pair_iptm"]],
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
    """Read a ``cf-af2`` or ``cf-ef2`` fold's confidences into metrics.

    Both ports write AlphaFold 3's file layout with a shorter summary than ``cf-af3``'s: they rank
    nothing, so there is no ``ranking_score``, ``fraction_disordered`` or ``has_clash``, which is why
    :func:`colabfold_metrics` cannot read them.

    Args:
        confidences (dict[str, Any]): The parsed ``<out>_confidences.json``.
        summary (dict[str, Any]): The parsed ``<out>_summary_confidences.json``.

    The chain-level fields are left out, unlike :func:`colabfold_metrics`. No tool on these two
    binaries reports them, and the builds disagree about whether they are written at all:
    ``cf-ef2`` writes no ``chain_plddt`` on Apple silicon, and writes it on CUDA only when its atom
    and pLDDT arrays agree in length.

    Returns:
        dict[str, Any]: ``ptm``, ``iptm`` (None for a single chain), ``plddt`` (0-1),
            ``pae`` (token x token, Angstroms) and ``avg_pae``.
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
