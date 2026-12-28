"""proto_tools/tools/structure_prediction/opendde/helpers.py.

Shared helpers for OpenDDE structure prediction: build the OpenDDE inference
JSON job dict from a complex's chains, choose each chain's MSA rows, and fold on the colabfold backend.
"""

import os
from dataclasses import dataclass
from logging import getLogger
from typing import Any

from proto_tools.entities.ligands import Fragment
from proto_tools.entities.msa import MSA
from proto_tools.tools.structure_prediction.msa_plan import (
    SentMSA,
    af3_style_pairing,
    protein_chain_msas,
    short_chain_reason,
)
from proto_tools.tools.structure_prediction.prediction_job import (
    AF3JobJSON,
    InlineMSA,
    colabfold_job,
    colabfold_metrics,
)
from proto_tools.tools.structure_prediction.shared_data_models import (
    Chain,
    Complex,
    ComplexMSAs,
    resolve_chain_ids,
    write_paired_a3m_with_uniprot_headers,
    write_query_only_a3m,
)
from proto_tools.utils import ToolInstance

logger = getLogger(__name__)


def _ccd_code(code: str) -> str:
    """Return an OpenDDE-style ``CCD_``-prefixed code, tolerating an already-prefixed value."""
    return code if code.startswith("CCD_") else f"CCD_{code}"


@dataclass(frozen=True)
class OpenDDEChainMSA:
    """The alignment rows OpenDDE is given for one protein chain.

    Attributes:
        chain_id (str): The chain's ID in the job.
        index (int): The chain's index in the complex.
        sequence (str): The chain's sequence.
        unpaired (MSA | None): Its unpaired rows, or None when it has none and gets its query alone.
        paired (MSA | None): Its rows aligned by row across chains, or None when the MSAs are not paired.
        sent (SentMSA): The rows sent, for the MSA report.
    """

    chain_id: str
    index: int
    sequence: str
    unpaired: MSA | None
    paired: MSA | None
    sent: SentMSA


def opendde_chain_msas(sp_complex: Complex, complex_msas: ComplexMSAs) -> list[OpenDDEChainMSA]:
    """Return each protein chain's rows for OpenDDE's unpaired and paired MSA slots.

    - Unpaired: the chain's deep unpaired MSA, else its primary one. Chains with the same sequence
      share the first one's rows. A chain with no rows gets its query alone.
    - Paired: when the supplied MSAs are paired, the chain's primary MSA, which is aligned by row
      across chains. OpenDDE also merges these rows into the unpaired ones (``msa_pair_as_unpair``,
      on by default), so they are always sent; they pair across chains only as
      ``af3_style_pairing`` says.

    Args:
        sp_complex (Complex): Complex whose protein chains are being aligned.
        complex_msas (ComplexMSAs): Per-chain MSAs keyed by chain index.

    Returns:
        list[OpenDDEChainMSA]: One entry per protein chain, in chain order.
    """
    chains = protein_chain_msas(sp_complex.chains, complex_msas)
    pairs = af3_style_pairing(
        (chain.chain.sequence for chain in chains),
        sum(chain.primary is not None for chain in chains),
        complex_msas.paired,
    )
    shared: dict[str, MSA] = {}
    result: list[OpenDDEChainMSA] = []
    for chain in chains:
        sequence = chain.chain.sequence
        own = chain.unpaired or chain.primary
        unpaired = shared.setdefault(sequence, own) if own is not None else None
        unpaired_rows = len(unpaired) if unpaired is not None else 1
        paired_msa = chain.primary if complex_msas.paired else None
        paired = paired_msa is not None and pairs
        sent = SentMSA(
            rows=len(paired_msa) if paired_msa is not None else unpaired_rows,
            # Without a deep unpaired MSA the unpaired rows repeat the paired ones: no extra depth.
            unpaired_rows=unpaired_rows - 1 if paired and chain.unpaired is not None else 0,
            paired=paired,
            ignored_reason=short_chain_reason(chain.chain, "OpenDDE"),
        )
        result.append(OpenDDEChainMSA(chain.chain_id, chain.index, sequence, unpaired, paired_msa, sent))
    return result


def build_chain_msa_paths(
    sp_complex: Complex,
    complex_msas: "ComplexMSAs | None",
    temp_dir: str,
    verbose: int = 0,
) -> tuple[dict[str, str], dict[str, str], dict[int, SentMSA]]:
    """Write per-chain A3M files for OpenDDE's ``unpairedMsaPath`` and ``pairedMsaPath``.

    OpenDDE takes one A3M path per protein chain for each of two roles and builds the MSA features
    itself. The rows are those of :func:`opendde_chain_msas`:

    - ``unpairedMsaPath``: per-chain depth. Identical sequences share a single file.
    - ``pairedMsaPath``: the rows aligned by species, written with UniProt-style headers via
      ``write_paired_a3m_with_uniprot_headers``. OpenDDE's ``_UNIPROT_REGEX`` then extracts a
      species id for each row and ``MSAPairingEngine.pair_chains_by_species`` pairs across chains.

    Whenever ``complex_msas`` is given, every protein chain gets an ``unpairedMsaPath``,
    query-only for chains without rows: OpenDDE searches its own MSA server for the whole
    complex if any chain lacks one, overwriting the supplied MSAs.

    Args:
        sp_complex (Complex): Complex whose protein chains are being aligned.
        complex_msas (ComplexMSAs | None): Per-chain MSAs keyed by chain index.
        temp_dir (str): Scratch directory for the written A3M files.
        verbose (int): Verbosity level (truthy = log per-chain assignment).

    Returns:
        tuple[dict[str, str], dict[str, str], dict[int, SentMSA]]:
            ``(unpaired_paths, paired_paths, sent)``. The paths map a protein chain ID to its A3M
            file (``paired_paths`` is empty unless the MSAs are paired); ``sent`` records the
            rows written per protein chain index.
    """
    unpaired_paths: dict[str, str] = {}
    paired_paths: dict[str, str] = {}
    sent: dict[int, SentMSA] = {}
    if complex_msas is None:
        return unpaired_paths, paired_paths, sent

    msa_dir = os.path.join(temp_dir, "msas")
    os.makedirs(msa_dir, exist_ok=True)
    # Identical chains share the first chain's unpaired a3m.
    written: dict[str, str] = {}
    for chain in opendde_chain_msas(sp_complex, complex_msas):
        a3m_path = os.path.join(msa_dir, f"chain_{chain.chain_id}_{chain.index}.a3m")
        if chain.unpaired is None:
            write_query_only_a3m(chain.sequence, a3m_path)
            unpaired_paths[chain.chain_id] = a3m_path
            if verbose:
                logger.info("Assigned query-only MSA to chain %s, which has no alignment rows", chain.chain_id)
        else:
            if chain.sequence not in written:
                chain.unpaired.to_a3m_file(a3m_path, query_index=0)
                written[chain.sequence] = a3m_path
            unpaired_paths[chain.chain_id] = written[chain.sequence]
        if chain.paired is not None:
            paired_path = os.path.join(msa_dir, f"chain_{chain.chain_id}_{chain.index}.paired.a3m")
            write_paired_a3m_with_uniprot_headers(chain.paired, paired_path)
            paired_paths[chain.chain_id] = paired_path
        sent[chain.index] = chain.sent
        if verbose:
            logger.info(
                f"Assigned MSA to chain {chain.chain_id} (paired={'yes' if chain.chain_id in paired_paths else 'no'})"
            )
    return unpaired_paths, paired_paths, sent


def colabfold_opendde_job(
    sp_complex: Complex, complex_msas: "ComplexMSAs | None", name: str, seed: int
) -> tuple[AF3JobJSON, dict[int, SentMSA]]:
    """Build the ``cf-af3`` job for a complex, with the rows the reference is written inline.

    Args:
        sp_complex (Complex): The complex to fold.
        complex_msas (ComplexMSAs | None): Per-chain MSAs for this complex.
        name (str): The job's name.
        seed (int): The job's seed.

    Returns:
        tuple[AF3JobJSON, dict[int, SentMSA]]: The job, and the rows sent per protein chain index.
    """
    chains = opendde_chain_msas(sp_complex, complex_msas) if complex_msas is not None else []
    msas = {
        chain.index: InlineMSA(
            unpaired=[chain.sequence] if chain.unpaired is None else chain.unpaired.to_a3m_string().split("\n")[1::2],
            paired=None if chain.paired is None else list(chain.paired.aligned_sequences),
        )
        for chain in chains
    }
    return colabfold_job(sp_complex, name, [seed], msas), {chain.index: chain.sent for chain in chains}


def fold_on_colabfold(
    toolkit: str,
    config: Any,
    sp_complex: Complex,
    complex_msas: "ComplexMSAs | None",
    seed: int,
    instance: Any,
) -> tuple[str, dict[str, Any], dict[int, SentMSA]]:
    """Fold one complex on the ``colabfold`` backend and read back OpenDDE's metrics.

    The chains get the rows the reference is written (:func:`opendde_chain_msas`), inline in the
    job. The toolkit's worker turns the settings sent here into ``cf-af3`` flags.

    Args:
        toolkit (str): The toolkit whose ``colabfold`` worker folds the job.
        config (Any): The toolkit's config.
        sp_complex (Complex): The complex to fold.
        complex_msas (ComplexMSAs | None): Per-chain MSAs for this complex.
        seed (int): The complex's seed.
        instance (Any): Optional ToolInstance for persistent execution.

    Returns:
        tuple[str, dict[str, Any], dict[int, SentMSA]]: The best sample's mmCIF, its metrics, and the
            rows sent per protein chain index.
    """
    job, sent = colabfold_opendde_job(sp_complex, complex_msas, toolkit, seed)
    result = ToolInstance.dispatch(
        toolkit,
        {
            "job": job,
            "device": config.device,
            "seed": seed,
            "num_samples": config.num_samples,
            "num_steps": config.num_steps,
            "num_cycles": config.num_cycles,
        },
        instance=instance,
        config=config,
    )
    # The best sample by ranking score, as the reference keeps; cf-af3 scores these models with the same formula.
    sample = max(result["samples"], key=lambda sample: sample["summary"]["ranking_score"])
    fold = colabfold_metrics(sample["confidences"], sample["summary"])
    metrics: dict[str, Any] = {
        "avg_plddt": fold["plddt"],
        "ptm": fold["ptm"],
        "iptm": fold["iptm"] or 0.0,
        "gpde": fold["gpde"],
        "ranking_score": fold["ranking_score"],
        "has_clash": fold["has_clash"],
    }
    if config.include_pae_matrix:
        metrics["avg_pae"] = fold["avg_pae"]
        metrics["pae"] = fold["pae"]
    return sample["structure"], metrics, sent


def complex_to_opendde_json(
    chains: list[Chain | Fragment],
    name: str,
    seeds: list[int],
    chain_msa_paths: dict[str, str] | None = None,
    chain_paired_msa_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert a complex's chains to a single OpenDDE inference JSON job dict.

    The OpenDDE JSON dialect is documented at
    https://github.com/aurekaresearch/OpenDDE/blob/main/docs/infer_json_format.md .
    Each entity is one ``sequences`` entry keyed by its OpenDDE type
    (``proteinChain`` / ``dnaSequence`` / ``rnaSequence`` / ``ligand``) with a
    ``count`` and single-element ``id`` list. Ligands prefer the CCD code, falling
    back to the SMILES string. Protein chains receive an ``unpairedMsaPath`` when a
    caller-supplied MSA is available; otherwise OpenDDE folds them single-sequence.

    Args:
        chains (list[Chain | Fragment]): Biopolymer chains and/or ligand fragments.
        name (str): Job name; drives OpenDDE's output path (``<out>/<name>/...``).
        seeds (list[int]): OpenDDE ``modelSeeds`` for this job.
        chain_msa_paths (dict[str, str] | None): Chain ID → unpaired A3M path for
            protein chains. Chains absent from the map fold single-sequence.
        chain_paired_msa_paths (dict[str, str] | None): Chain ID → paired A3M path
            (taxonomy-aligned) for heterocomplex pairing. Chains absent from the map
            get no ``pairedMsaPath``.

    Returns:
        dict[str, Any]: One OpenDDE job object (wrap in a list before writing).
    """
    chain_msa_paths = chain_msa_paths or {}
    chain_paired_msa_paths = chain_paired_msa_paths or {}
    chain_ids = resolve_chain_ids(chains)
    sequences: list[dict[str, Any]] = []

    for idx, chain in enumerate(chains):
        chain_id = chain_ids[idx]

        if isinstance(chain, Fragment):
            # OpenDDE reads a CCD code only when it is ``CCD_``-prefixed; any other
            # string is parsed as SMILES. Prefer the CCD code, fall back to raw SMILES.
            if chain.ccd_code:
                ligand_ref = _ccd_code(chain.ccd_code)
            elif chain.smiles:
                ligand_ref = chain.smiles
            else:
                raise ValueError(
                    f"Ligand chain {chain_id!r} has neither a CCD code nor a SMILES string; "
                    "OpenDDE requires one of them to place a ligand."
                )
            sequences.append({"ligand": {"ligand": ligand_ref, "count": 1, "id": [chain_id]}})
            continue

        entity_key = {"protein": "proteinChain", "dna": "dnaSequence", "rna": "rnaSequence"}.get(
            chain.entity_type or ""
        )
        if entity_key is None:
            raise ValueError(f"OpenDDE does not support entity type {chain.entity_type!r} for chain {chain_id!r}.")
        entry: dict[str, Any] = {"sequence": chain.sequence, "count": 1, "id": [chain_id]}

        if chain.modifications:
            # OpenDDE expects CCD codes prefixed with ``CCD_``; proto_tools stores the bare code.
            if chain.entity_type == "protein":
                entry["modifications"] = [
                    {"ptmType": _ccd_code(mod.modification_code), "ptmPosition": mod.position}
                    for mod in chain.modifications
                ]
            else:
                entry["modifications"] = [
                    {"modificationType": _ccd_code(mod.modification_code), "basePosition": mod.position}
                    for mod in chain.modifications
                ]

        if chain.entity_type == "protein" and chain_id in chain_msa_paths:
            entry["unpairedMsaPath"] = chain_msa_paths[chain_id]
        if chain.entity_type == "protein" and chain_id in chain_paired_msa_paths:
            entry["pairedMsaPath"] = chain_paired_msa_paths[chain_id]

        sequences.append({entity_key: entry})

    return {"name": name, "modelSeeds": list(seeds), "sequences": sequences}
