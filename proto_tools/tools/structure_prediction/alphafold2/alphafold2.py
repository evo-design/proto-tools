"""Predict protein structures with AlphaFold2 through the ColabDesign JAX wrapper."""

import logging
from typing import Any, ClassVar

from pydantic import field_validator

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.entities.structures.msa_conditioning import MSASubsampling
from proto_tools.entities.structures.structure import BFactorType, Structure
from proto_tools.tools.structure_prediction.msa_plan import SentMSA
from proto_tools.tools.structure_prediction.prediction_job import (
    AF3MSASlot,
    a3m_text,
    af3_msa_slots,
    colabfold_fold_metrics,
    colabfold_job,
    inline_msa,
)
from proto_tools.tools.structure_prediction.shared_data_models import (
    Chain,
    Complex,
    ComplexMSAs,
    MSAStructurePredictionConfig,
    StructurePredictionInput,
    StructurePredictionOutput,
    align_with_input,
    resolve_chain_ids,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    ConfigField,
    ToolInstance,
    return_invalid_protein_chars,
)
from proto_tools.utils.progress import progress_bar
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)


# ============================================================================
# Data Models
# ============================================================================
# Input:
class AlphaFold2Input(StructurePredictionInput):
    """Input object for AlphaFold2 structure prediction.

    Provide proteins for 3D structure prediction with AlphaFold2 through the
    ColabDesign JAX wrapper.

    Inherits from ``StructurePredictionInput``.

    Attributes:
        complexes (list[Complex]): List of complexes to predict
            structures for. Inherited from ``StructurePredictionInput``. Each complex
            can contain one or more protein chains.
        msas (list[ComplexMSAs] | None): Pre-computed MSAs, one
            entry per complex. Each entry is a ``ComplexMSAs`` (per-chain MSAs keyed by
            chain index); ``paired=True`` marks rows taxonomy-aligned across chains. Populated by preprocess() or supplied directly.
            Default: None.

    Note:
        AlphaFold2 only supports protein sequences (amino acids). DNA, RNA, ligands,
        and glycans are not supported. Sequences can include 'X' for unknown amino
        acids. Entity types are automatically inferred if not provided.
    """

    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]] = {"protein"}
    ALLOWS_CHAIN_MODIFICATIONS = False

    @field_validator("complexes", check_fields=False)
    @classmethod
    def validate_complexes(cls, complexes: list[Complex]) -> list[Complex]:
        """Validate that complexes contain valid protein sequences.

        Args:
            complexes (list[Complex]): Complexes to validate.

        Checks:
        - Valid protein characters (including 'X' for unknown)

        Note:
            Entity type validation (proteins only) is handled automatically
            by the base class using SUPPORTED_ENTITY_TYPES.
        """
        for comp_idx, comp in enumerate(complexes):
            for chain_idx, chain_seq in enumerate(comp.chain_sequences):
                invalid_chars = return_invalid_protein_chars(chain_seq, additional_valid_chars="X")
                if invalid_chars:
                    raise ValueError(
                        f"Invalid protein characters in complex {comp_idx}, chain {chain_idx}: "
                        f"{', '.join(sorted(invalid_chars))}"
                    )

        return complexes

    def prepare_complexes(self) -> list[dict[str, Any]]:
        """Prepare complexes for AlphaFold2 inference.

        Returns:
            list[dict[str, Any]]: List of dicts with keys: complex_idx, chains, chain_ids, seq_lengths,
                num_chains, total_residues
        """
        prepared_complexes = []
        for comp_idx, comp in enumerate(self.complexes):
            chain_sequences = comp.chain_sequences  # SUPPORTED_ENTITY_TYPES rejects ligands upstream
            seq_lengths = [len(s) for s in chain_sequences]
            prepared_complexes.append(
                {
                    "complex_idx": comp_idx,
                    "chains": chain_sequences,
                    "chain_ids": resolve_chain_ids(comp.chains),
                    "seq_lengths": seq_lengths,
                    "num_chains": comp.num_chains(),
                    "total_residues": comp.sum_of_chain_lengths(),
                }
            )
        return prepared_complexes


class AlphaFold2Metrics(Metrics):
    """Per-structure metrics emitted by AlphaFold2 prediction.

    Attributes:
        primary_metric (str | None): Defaults to ``"avg_plddt"`` for AlphaFold2.

    Metrics documented in ``metric_spec``:
        avg_plddt (float): Average predicted LDDT score (0-1). Always present.
        ptm (float): Predicted TM-score (0-1). Always present.
        iptm (float): Interface predicted TM-score (0-1). Multi-chain input only.
        avg_pae (float): Average predicted aligned error. Always present.
        pae (list[list[float]]): Full per-residue PAE matrix in Å. Present when include_pae_matrix=True.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "avg_plddt": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "ptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "iptm": {
            "availability": "multi-chain input only",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "avg_pae": {"availability": "always", "type": "float", "min": 0.0, "max": None, "better_values_are": "lower"},
        "pae": {
            "availability": "when include_pae_matrix=True",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": None,
            "better_values_are": "lower",
        },
    }
    primary_metric: str | None = "avg_plddt"


# Output:
class AlphaFold2Output(StructurePredictionOutput):
    """AlphaFold2 prediction output.

    Attributes:
        structures (list[Structure]): Predicted structures, each carrying an
            :class:`AlphaFold2Metrics` instance on ``.metrics``.
    """


# Config:
class AlphaFold2Config(MSAStructurePredictionConfig):
    """Configuration object for AlphaFold2 structure prediction.

    Configure AlphaFold2 prediction through the ColabDesign JAX wrapper.

    Inherits from ``MSAStructurePredictionConfig``.

    Attributes:
        num_recycles (int): Number of recycling iterations through the model.
            Higher values can improve accuracy at the cost of computation time.
            Range: 0 or greater. Default: 3.

        active_models (list[int]): Which of AlphaFold2's 5 independently trained
            parameter sets to fold, each 1 to 5 and each named at most once.
            Every listed set is folded and the best-ranked fold is returned,
            ranked as ColabFold ranks its own five. Default: ``[1]``.

        use_msa (bool): Whether to generate and use Multiple Sequence Alignments (MSAs)
            for protein chains using MMseqs2 homology search. Supplied MSAs are always
            used and override ``use_msa=False``. Inherited from
            ``MSAStructurePredictionConfig``. Default: ``True``.

        pair_heterocomplex_msas (bool): Whether heterocomplex protein chains
            should use taxonomy-paired MSA generation. Inherited from
            ``MSAStructurePredictionConfig``. Default: ``True``.

        msa_search_config (Mmseqs2HomologySearchConfig | None): Configuration for
            MMseqs2 homology search (MSA generation). Only used when ``use_msa=True``.
            Inherited from ``MSAStructurePredictionConfig``. Default: ``None``.

        device: Device to run the model on (``"cuda"``, ``"cpu"``). Inherited
            from ``StructurePredictionConfig``. Default: ``"cuda"``.

        include_pae_matrix (bool): Inherited. Default: ``False``.

        verbose: Verbosity level (0=quiet, 1=info, 2=debug, 3=raw subprocess
            stderr). Inherited from ``BaseConfig``. Default: ``0``.
    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, COLABFOLD: {"cuda", "mps"}}

    num_recycles: int = ConfigField(
        title="Number of Recycles",
        default=3,
        ge=0,
        description="Recycling iterations through the model. Higher = more accurate but slower.",
    )
    active_models: list[int] = ConfigField(
        title="Active Models",
        default=[1],
        description="Which of AlphaFold2's 5 trained parameter sets to fold; the best-ranked one is returned.",
    )

    @field_validator("active_models")
    @classmethod
    def _validate_active_models(cls, value: list[int]) -> list[int]:
        """Require a non-empty set of distinct parameter sets, each one of AlphaFold2's five."""
        if not value:
            raise ValueError("active_models needs at least one parameter set, e.g. [1].")
        if len(set(value)) != len(value):
            raise ValueError(f"active_models must not repeat a parameter set: {value}.")
        if any(number < 1 or number > 5 for number in value):
            raise ValueError(f"active_models takes AlphaFold2's parameter sets 1 to 5: {value}.")
        return value


# ============================================================================
# Tool Implementation
# ============================================================================
def ranking_score(plddt: float, ptm: float, iptm: float | None, num_chains: int) -> float:
    """Return ColabFold's ``rank_by="auto"`` score, which decides which parameter set's fold is kept.

    ColabFold folds every parameter set and keeps the best rather than averaging across them
    (``colabfold/batch.py``, and its ``alphafold/common/confidence.py`` ``ranking_confidence``):
    ``0.8 * ipTM + 0.2 * pTM`` for a complex, mean pLDDT for a single chain.

    Args:
        plddt (float): The fold's mean pLDDT.
        ptm (float): Its pTM.
        iptm (float | None): Its ipTM, which only a complex has.
        num_chains (int): Chains in the complex, which picks the metric as ``is_complex`` does.

    Returns:
        float: The score, comparable only against other folds of the same complex.
    """
    if num_chains > 1 and iptm is not None:
        return 0.8 * float(iptm) + 0.2 * float(ptm)
    return float(plddt)


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return AlphaFold2Input(complexes=["MKTL"])  # type: ignore[list-item]


def _alphafold2_sent_msas(
    complex_msas: ComplexMSAs | None,
    num_chains: int,
    per_chain_msas_a3m: list[str | None] | None,
    unpaired_per_chain_msas_a3m: list[str | None] | None,
) -> dict[int, SentMSA]:
    """The rows ColabDesign receives per chain from this request's payload.

    Heteromers send each chain's own A3M; the standalone stacks the deep unpaired rows beneath
    them only for paired MSAs. Monomers and homo-oligomers send chain 0's alignment, which
    ColabDesign tiles across every copy.
    """
    if complex_msas is None:
        return {}
    with_rows = set(complex_msas.per_chain) | set(complex_msas.unpaired_per_chain or {})
    if per_chain_msas_a3m is not None:
        primary, unpaired = complex_msas.per_chain, complex_msas.unpaired_per_chain or {}
        unpaired_sent = unpaired_per_chain_msas_a3m or [None] * num_chains
        stacks_unpaired = complex_msas.paired and any(per_chain_msas_a3m)
        sent = {
            i: SentMSA(
                rows=len(primary[i]) if a3m else 0,
                # The standalone appends each chain's unpaired rows below its query, not the query itself.
                unpaired_rows=len(unpaired[i]) - 1 if stacks_unpaired and unpaired_sent[i] else 0,
                paired=complex_msas.paired and bool(a3m),
            )
            for i, a3m in enumerate(per_chain_msas_a3m)
        }
        reason = "AlphaFold2 adds a heteromer's unpaired rows only beneath paired primary alignments"
        for i in with_rows:
            if not (sent[i].rows or sent[i].unpaired_rows):
                sent[i] = SentMSA(ignored_reason=reason)
        return sent
    chain0 = complex_msas.per_chain.get(0)
    if chain0 is None:
        reason = "AlphaFold2 folds monomers and homo-oligomers from chain 0's alignment; chain 0 had none"
        return {i: SentMSA(ignored_reason=reason) for i in with_rows}
    return {i: SentMSA(rows=len(chain0)) for i in range(num_chains)}


@tool(
    key="alphafold2-prediction",
    label="AlphaFold2 Structure Prediction",
    category="structure_prediction",
    input_class=AlphaFold2Input,
    config_class=AlphaFold2Config,
    output_class=AlphaFold2Output,
    metrics_class=AlphaFold2Metrics,
    description="Protein structure prediction using AlphaFold2 via ColabDesign",
    uses_gpu=True,
    pin_visible_devices=True,
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=1,
    cacheable=True,
    stochastic=True,
)
def run_alphafold2(
    inputs: AlphaFold2Input,
    config: AlphaFold2Config,
    instance: Any = None,
) -> AlphaFold2Output:
    """Predict protein 3D structures using AlphaFold2.

    Uses the original AlphaFold2 model via the ColabDesign JAX wrapper to predict
    3D structures of protein sequences. Supports optional MSA generation via
    MMseqs2 homology search for improved accuracy.

    Args:
        inputs (AlphaFold2Input): Validated input containing one or more protein
            complexes to predict structures for.
        config (AlphaFold2Config): Validated AlphaFold2 configuration specifying
            MSA settings, recycling, and model parameters.
        instance (Any): A ToolInstance, or a string referencing one pre-registered via
            ToolInstance.get/persist_tool (unknown names raise); None runs one-shot.

    Returns:
        AlphaFold2Output: Structured output containing:
            - ``structures``: List of ``Structure`` instances, one per input complex
            - Each structure includes coordinates and confidence metrics:
                    avg_plddt: Average per-residue confidence (pLDDT).
                        Range: 0.0-1.0. This is the primary quality metric.

                    ptm: Predicted Template Modeling score measuring overall
                        structural accuracy. Range: 0.0-1.0.

                    iptm: Interface PTM score for multi-chain
                        complexes. Range: 0.0-1.0. None for single-chain predictions.

                    avg_pae: Average Predicted Aligned Error.
                        Lower values indicate more confident relative positioning.

    See Also:
        - AlphaFold2 paper: https://doi.org/10.1038/s41586-021-03819-2
        - ColabDesign: https://github.com/sokrypton/ColabDesign

    Example:
        >>> inputs = AlphaFold2Input(complexes=["MVLSPADKTNVKAAW"])
        >>> config = AlphaFold2Config(use_msa=False, verbose=True)
        >>> result = run_alphafold2(inputs, config)
        >>> print(f"Average pLDDT: {result.structures[0].metrics.avg_plddt:.2f}")
    """
    prepared_complexes = inputs.prepare_complexes()
    base_seed = config.seed if config.seed is not None else config.get_random_int()

    structure_outputs = []

    for complex_data in progress_bar(
        prepared_complexes,
        desc="Folding structures (AlphaFold2)",
        unit="structure",
    ):
        # Advance the seed per complex so duplicate inputs get distinct seeds.
        seed = base_seed + complex_data["complex_idx"]
        if config.backend == COLABFOLD:
            structure_outputs.append(
                _run_on_colabfold(
                    config,
                    inputs.complexes[complex_data["complex_idx"]],
                    inputs.msas[complex_data["complex_idx"]] if inputs.msas else None,
                    instance,
                    seed,
                )
            )
            continue
        # Attach MSAs: single-chain/homo-oligomer pass one A3M (ColabDesign tiles it); heteromultimers pass per-chain A3Ms stitched into a block-diagonal MSA downstream.
        msa_a3m_content: str | None = None
        per_chain_msas_a3m: list[str | None] | None = None
        unpaired_per_chain_msas_a3m: list[str | None] | None = None
        is_paired = False
        if inputs.msas:
            complex_msas = inputs.msas[complex_data["complex_idx"]]
            per_chain, unpaired_per_chain, is_paired = (
                complex_msas.per_chain,
                complex_msas.unpaired_per_chain,
                complex_msas.paired,
            )
            # Treat a complex of identical chains as a homo-oligomer that shares one MSA
            num_chains = complex_data["num_chains"]
            is_homooligomer = num_chains > 1 and len(set(complex_data["chains"])) == 1

            if num_chains == 1 or is_homooligomer:
                msa = per_chain.get(0)
                if msa is not None:
                    msa_a3m_content = msa.to_a3m_string()
                    if config.verbose:
                        logger.info(f"Loaded MSA for complex {complex_data['complex_idx']} ({len(msa)} sequences)")
            else:
                # Serialize each chain's MSA, using None for chains without one
                per_chain_msas_a3m = [
                    per_chain[i].to_a3m_string() if i in per_chain else None for i in range(num_chains)
                ]
                # Deep per-chain unpaired MSAs ride alongside the paired rows for block-diagonal depth.
                if unpaired_per_chain:
                    unpaired_per_chain_msas_a3m = [
                        unpaired_per_chain[i].to_a3m_string() if i in unpaired_per_chain else None
                        for i in range(num_chains)
                    ]
                if config.verbose:
                    depths = [len(per_chain[i]) if i in per_chain else 0 for i in range(num_chains)]
                    logger.info(
                        f"Loaded per-chain MSAs for complex {complex_data['complex_idx']} "
                        f"(depths={depths}, paired={is_paired})"
                    )

        # Prepare input data for standalone dispatch
        input_data = {
            "operation": "predict",
            "complex_data": complex_data,
            "num_recycles": config.num_recycles,
            "active_models": config.active_models,
            "seed": seed,
            "msa_a3m_content": msa_a3m_content,
            "per_chain_msas_a3m": per_chain_msas_a3m,
            "is_paired": is_paired,
            "unpaired_per_chain_msas_a3m": unpaired_per_chain_msas_a3m,
            "device": config.device,
            "verbose": config.verbose,
            "include_pae_matrix": config.include_pae_matrix,
        }

        # Dispatch to standalone subprocess
        output_data = ToolInstance.dispatch(
            "alphafold2",
            input_data,
            instance=instance,
            config=config,
        )

        # Post-process: create Structure from the best-ranked parameter set's PDB
        best = max(
            output_data["candidates"],
            key=lambda candidate: ranking_score(
                candidate["avg_plddt"], candidate["ptm"], candidate.get("iptm"), complex_data["num_chains"]
            ),
        )
        metrics = AlphaFold2Metrics(
            avg_plddt=best["avg_plddt"],
            ptm=best["ptm"],
            iptm=best.get("iptm"),
            avg_pae=best.get("avg_pae"),
            pae=best.get("pae"),
        )

        # Build the Structure from the predicted PDB
        comp = inputs.complexes[complex_data["complex_idx"]]
        structure = Structure(
            structure=best["pdb"],
            # ColabDesign's save_pdb writes B-factors as 100 * plddt (0-100 scale).
            b_factor_type=BFactorType.PLDDT,
            metrics=metrics,
            source="alphafold2-prediction",
        )
        # Align output chains with the input complex and report the MSA rows ColabDesign received
        complex_msas = inputs.msas[complex_data["complex_idx"]] if inputs.msas else None
        msa_sent = _alphafold2_sent_msas(
            complex_msas, complex_data["num_chains"], per_chain_msas_a3m, unpaired_per_chain_msas_a3m
        )
        structure_outputs.append(
            align_with_input(
                structure,
                comp.chains,
                complex_msas=complex_msas,
                report_msa=True,
                msa_sent=msa_sent,
                msa_subsampling=MSASubsampling(mode="stochastic", max_rows=512, max_extra_rows=1024),
            )
        )

    return AlphaFold2Output(
        structures=structure_outputs,
        metadata={
            "num_complexes": len(structure_outputs),
            "total_chains": sum(s.num_chains for s in structure_outputs),
        },
    )


def _colabfold_slots(job: dict[str, Any], sp_complex: Complex, complex_msas: ComplexMSAs | None) -> list[AF3MSASlot]:
    """The unpaired and paired rows each protein chain of ``job`` receives."""
    return af3_msa_slots(
        job,
        sp_complex,
        complex_msas.per_chain if complex_msas else {},
        complex_msas.unpaired_per_chain if complex_msas else None,
        bool(complex_msas and complex_msas.paired),
        # AlphaFold2 featurises a short chain's rows on both backends, so none of them goes unused.
        None,
    )


def _colabfold_chain_a3ms(
    slots: list[AF3MSASlot], sp_complex: Complex
) -> tuple[list[str], list[str], dict[int, SentMSA]]:
    """Each chain copy's unpaired and paired A3M text, for ``cf-af2``'s ``--a3m`` and ``--paired-a3m``.

    ``cf-af2`` wants one path per chain copy, so a chain the bundle gives no rows takes its own query
    alone, and a homo-oligomer's copies repeat chain 0's alignment as ColabDesign tiles it. The rows'
    headers are row numbers, so the port pairs the chains by position rather than by species.

    Args:
        slots (list[AF3MSASlot]): The rows each protein chain receives.
        sp_complex (Complex): The complex being folded.

    Returns:
        tuple[list[str], list[str], dict[int, SentMSA]]: The unpaired and the paired text per
            chain, in chain order, and the rows each chain was written, keyed by chain index. The
            paired list is empty when nothing in the complex pairs.
    """
    by_index = {slot.chain_index: slot for slot in slots}
    # AlphaFold2Input supports protein chains alone, so every chain carries a sequence.
    sequences = [chain.sequence for chain in sp_complex.chains if isinstance(chain, Chain)]
    shared = by_index.get(0) if len(set(sequences)) == 1 else None
    unpaired_texts, paired_texts = [], []
    sent: dict[int, SentMSA] = {}
    for index, sequence in enumerate(sequences):
        slot = by_index.get(index, shared)
        if slot is None:
            unpaired_texts.append(f">query\n{sequence}\n")
            paired_texts.append("")
            continue
        msa = inline_msa(slot.unpaired, slot.paired)
        unpaired_texts.append(a3m_text(msa.unpaired))
        paired_texts.append("" if msa.paired is None else a3m_text(msa.paired))
        # A tiled copy is written chain 0's rows, so it is recorded as having received them.
        sent[index] = slot.sent
    if not any(paired_texts):
        return unpaired_texts, [], sent
    # The port parses every paired entry once one of them is set, so a chain the block misses pairs
    # its query row alone and is gap-padded beneath, as the reference pads it into its own stack.
    queries = (f">query\n{sequence}\n" for sequence in sequences)
    return unpaired_texts, [text or query for text, query in zip(paired_texts, queries, strict=True)], sent


def _run_on_colabfold(
    config: AlphaFold2Config,
    sp_complex: Complex,
    complex_msas: ComplexMSAs | None,
    instance: Any,
    seed: int,
) -> Structure:
    """Fold one complex with ``cf-af2`` and report AlphaFold2's metrics.

    The chains get the same rows the reference is written, in files rather than in the job, since
    ``cf-af2`` refuses a job carrying its own alignments. The port then stacks them as
    AlphaFold-Multimer does, where the reference hand-builds a block-diagonal stack: the same rows
    in, a different layout.
    """
    job = colabfold_job(sp_complex, "alphafold2", [seed], {})
    slots = _colabfold_slots(job, sp_complex, complex_msas)
    unpaired_texts, paired_texts, msa_sent = _colabfold_chain_a3ms(slots, sp_complex)
    result = ToolInstance.dispatch(
        "alphafold2",
        {
            "job": job,
            "device": config.device,
            "seed": seed,
            "num_recycles": config.num_recycles,
            "active_models": config.active_models,
            "num_chains": len(sp_complex.chains),
            "a3m": unpaired_texts,
            "paired_a3m": paired_texts,
        },
        instance=instance,
        config=config,
    )
    # One fold per parameter set, ranked as ColabFold ranks its five, not as cf-af2 would rank samples.
    num_chains = len(sp_complex.chains)
    metrics, sample = max(
        ((colabfold_fold_metrics(s["confidences"], s["summary"]), s) for s in result["samples"]),
        key=lambda scored: ranking_score(scored[0]["plddt"], scored[0]["ptm"], scored[0]["iptm"], num_chains),
    )
    structure = Structure(
        structure=sample["structure"],
        b_factor_type=BFactorType.PLDDT,
        metrics=AlphaFold2Metrics(
            avg_plddt=metrics["plddt"],
            ptm=metrics["ptm"],
            iptm=metrics["iptm"],
            avg_pae=metrics["avg_pae"],
            pae=metrics["pae"] if config.include_pae_matrix else None,
        ),
        source="alphafold2-prediction",
    )
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        msa_subsampling=MSASubsampling(mode="stochastic", max_rows=512, max_extra_rows=1024),
    )
