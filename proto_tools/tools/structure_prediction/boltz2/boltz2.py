"""proto_tools/tools/structure_prediction/boltz2/boltz2.py.

Protein structure prediction using Boltz2.

Example:
    >>> from proto_tools.tools.structure_prediction.boltz2 import run_boltz2, Boltz2Config, Boltz2Input
    >>> inputs = Boltz2Input(complexes=[["MVLSPADKTNVKAAW", "GSSGSSGSS"]])
    >>> result = run_boltz2(inputs, Boltz2Config())
    >>> print(f"Confidence: {result.structures[0].metrics['confidence_score']:.2f}")
"""

import os
import tempfile
from logging import getLogger
from typing import Any, ClassVar, cast

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.entities.structures import BFactorType, Structure
from proto_tools.tools.structure_prediction.boltz2.helpers import (
    BOLTZ2_SUBSAMPLED_ROWS,
    Boltz2ChainRows,
    boltz2_chain_rows,
    boltz2_msa_subsampling,
    build_chain_msa_paths,
    complex_to_yaml,
)
from proto_tools.tools.structure_prediction.prediction_job import InlineMSA, colabfold_job, colabfold_metrics
from proto_tools.tools.structure_prediction.shared_data_models import (
    Complex,
    ComplexMSAs,
    MSAStructurePredictionConfig,
    StructurePredictionInput,
    StructurePredictionOutput,
    align_with_input,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField, ToolInstance
from proto_tools.utils.progress import progress_bar
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = getLogger(__name__)


# ============================================================================
# Data Models
# ============================================================================
# Input:
# cf-af3 reads at most this many rows of one chain's alignment, Boltz-2's own default for max_msa_seqs.
COLABFOLD_MAX_CHAIN_ROWS = 8192


class Boltz2Input(StructurePredictionInput):
    """Input object for Boltz2 structure prediction.

    Provide proteins, DNA, RNA, and ligands for 3D structure prediction with Boltz2.

    Inherits from ``StructurePredictionInput``.

    Attributes:
        complexes (list[Complex]): List of complexes to predict
            structures for. Inherited from ``StructurePredictionInput``. Each complex
            can contain multiple chains of proteins, DNA, RNA, and/or ligands.
        msas (list[ComplexMSAs] | None): Pre-computed MSAs, one
            entry per complex. Each entry is a ``ComplexMSAs`` (per-chain MSAs keyed by
            chain index); ``paired=True`` marks rows taxonomy-aligned across chains. Populated by preprocess() or supplied directly.
            Default: None.

    Note:
        Boltz2 supports entity types: ``"protein"``, ``"dna"``, ``"rna"``, and ``"ligand"``.
        Entity types are automatically inferred if not explicitly provided. Invalid
        entity types will raise a validation error.
    """

    # Boltz2 supports all standard entity types except glycan
    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]] = {"protein", "dna", "rna", "ligand"}
    ALLOWS_CHAIN_MODIFICATIONS = False


class Boltz2Metrics(Metrics):
    """Per-structure metrics emitted by Boltz2 prediction.

    Metrics documented in ``metric_spec``:
        confidence_score (float): Overall confidence score. Always present.
        ptm (float): Predicted TM-score. Always present.
        iptm (float): Interface predicted TM-score. Always present.
        chain_ptm (list[float]): Per-chain pTM scores. Always present.
        chain_pair_iptm (list[list[float]]): Pairwise chain ipTM scores. Always present.
        avg_pae (float): Mean of the per-token PAE matrix in Å. Always present.
        pae (list[list[float]]): Full per-token PAE matrix in Å. Present when include_pae_matrix=True.
        ligand_iptm (float): Ligand interface pTM. Depends on complex composition.
        protein_iptm (float): Protein interface pTM. Depends on complex composition.
        avg_plddt (float): Mean per-residue pLDDT over the complex. Depends on complex composition.
        complex_iplddt (float): Complex interface predicted LDDT. Depends on complex composition.
        complex_pde (float): Complex predicted distance error. Depends on complex composition.
        complex_ipde (float): Complex interface PDE. Depends on complex composition.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "confidence_score": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "ptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "iptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "chain_ptm": {
            "availability": "always",
            "type": "list[float]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "chain_pair_iptm": {
            "availability": "always",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "avg_pae": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 32.0,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "pae": {
            "availability": "when include_pae_matrix=True",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 32.0,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "ligand_iptm": {
            "availability": "depends on complex composition",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "protein_iptm": {
            "availability": "depends on complex composition",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "avg_plddt": {
            "availability": "depends on complex composition",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "complex_iplddt": {
            "availability": "depends on complex composition",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "complex_pde": {
            "availability": "depends on complex composition",
            "type": "float",
            "min": 0.0,
            "max": 32.0,
            "better_values_are": "lower",
        },
        "complex_ipde": {
            "availability": "depends on complex composition",
            "type": "float",
            "min": 0.0,
            "max": 32.0,
            "better_values_are": "lower",
        },
    }
    primary_metric: str | None = "confidence_score"


# Output:
class Boltz2Output(StructurePredictionOutput):
    """Boltz2 prediction output.

    Attributes:
        structures (list[Structure]): Predicted structures, each carrying a
            :class:`Boltz2Metrics` instance on ``.metrics``.
    """


# Config:
class Boltz2Config(MSAStructurePredictionConfig):
    """Configuration object for Boltz2 structure prediction.

    Configure Boltz2 prediction for proteins, DNA, RNA, and ligands.

    Inherits from ``MSAStructurePredictionConfig``.

    Attributes:
        recycling_steps (int): Iterative refinement passes through the model.
            Higher = more accurate but slower. Default 3 (matches upstream).

        sampling_steps (int): Denoising steps in the diffusion process.
            Higher = more refined but slower. Default 200 (matches upstream).

        diffusion_samples (int): Independent structure samples per complex; the
            best by confidence is returned. Default 1 (matches upstream).

        step_scale (float): Diffusion step size (typical range 1.0-2.0). Lower =
            more sample diversity. Default 1.5 (matches upstream).

        max_msa_seqs (int): Maximum number of MSA sequences fed into the model.
            Lower to reduce GPU memory on deep MSAs. Default 8192.

        subsample_msa (bool): Randomly subsample the MSA on each run for sample
            diversity (loses determinism). Default False.

        num_workers (int): Number of dataloader workers for prediction.
            Automatically set to the minimum of available CPU cores or 4.
            Must be at least 1. Default: ``min(cpu_count, 4)``.
            On linux-aarch64 featurization runs in the worker process
            instead, since forked dataloader workers deadlock there.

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

        verbose: Whether to print status messages during execution including
            MSA generation, model loading, and prediction progress. Inherited from
            ``StructurePredictionConfig``. Default: ``False``.

        include_pae_matrix (bool): Attach ``pae`` (``avg_pae`` always emitted). Default: ``False``.

        timeout (int | None): Maximum execution time in seconds. ``None`` waits indefinitely. Default: 1200.

    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, COLABFOLD: {"cuda", "mps"}}

    recycling_steps: int = ConfigField(
        title="Number of Recycling Steps",
        default=3,
        ge=0,
        description="Iterative refinement passes through the model. Higher = more accurate but slower.",
        reload_on_change=(REFERENCE,),
    )
    sampling_steps: int = ConfigField(
        title="Number of Sampling Steps",
        default=200,
        ge=1,
        description="Denoising steps in the diffusion process. Higher = more refined but slower.",
        reload_on_change=(REFERENCE,),
    )
    diffusion_samples: int = ConfigField(
        title="Number of Diffusion Samples",
        default=1,
        ge=1,
        description="Structure samples per complex; best by confidence is kept. Higher = more thorough but slower.",
        reload_on_change=(REFERENCE,),
    )
    step_scale: float = ConfigField(
        title="Diffusion Step Scale",
        default=1.5,
        gt=0.0,
        description="Diffusion step size (typical range 1.0-2.0). Lower values produce more sample diversity.",
        reload_on_change=(REFERENCE,),
    )
    max_msa_seqs: int = ConfigField(
        title="Max MSA Sequences",
        default=8192,
        ge=1,
        description="Maximum number of MSA sequences fed into the model. Lower this to reduce GPU memory on deep MSAs.",
    )
    subsample_msa: bool = ConfigField(
        title="Subsample MSA",
        default=False,
        description="Randomly subsample the MSA on each run for sample diversity (loses determinism).",
        reload_on_change=(REFERENCE,),
    )
    num_workers: int = ConfigField(
        title="Number of Workers",
        default=min(os.cpu_count() or 4, 4),
        ge=1,
        description="Number of dataloader workers for prediction.",
        include_in_key=False,
        ignored_by=(COLABFOLD,),
    )
    timeout: int | None = ConfigField(
        title="Timeout",
        default=1200,
        ge=1,
        description="Maximum execution time in seconds.",
        include_in_key=False,
    )

    def incompatible_backend_reason(self, backend: str, device: str) -> str | None:
        """Reject ``max_msa_seqs`` above the per-chain alignment limit supported by ``cf-af3``."""
        if backend == COLABFOLD and self.max_msa_seqs > COLABFOLD_MAX_CHAIN_ROWS:
            return (
                f"max_msa_seqs={self.max_msa_seqs} is not implemented for backend 'colabfold', "
                f"which reads at most {COLABFOLD_MAX_CHAIN_ROWS} rows of a chain's alignment"
            )
        return super().incompatible_backend_reason(backend, device)

    @classmethod
    def minimal(cls, **kwargs: Any) -> "Boltz2Config":
        """One diffusion sample over 20 steps and one recycle (defaults: 1, 200, 3).

        The device, seed and placement tests only need the model to load and run, so one
        sample through a short diffusion schedule tests the same thing as the full one.

        Args:
            **kwargs (Any): Field values passed to the config constructor; they take precedence.

        Returns:
            Boltz2Config: Config with cheap-mode sampling applied.
        """
        kwargs.setdefault("recycling_steps", 1)
        kwargs.setdefault("sampling_steps", 20)
        kwargs.setdefault("diffusion_samples", 1)
        return cast("Boltz2Config", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return Boltz2Input(complexes=["MKTL"])  # type: ignore[list-item]


@tool(
    key="boltz2-prediction",
    label="Boltz2 Structure Prediction",
    category="structure_prediction",
    input_class=Boltz2Input,
    config_class=Boltz2Config,
    output_class=Boltz2Output,
    metrics_class=Boltz2Metrics,
    description="Multi-modal structure prediction using Boltz2",
    uses_gpu=True,
    device_count="1-2",
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=1,
    cacheable=True,
    stochastic=True,
)
def run_boltz2(inputs: Boltz2Input, config: Boltz2Config, instance: Any = None) -> Boltz2Output:
    """Predict 3D structures using Boltz2 multi-modal model.

    Uses Boltz2, a diffusion-based deep learning model, to predict 3D structures
    of proteins, DNA, RNA, ligands, and their complexes. Runs via local GPU
    execution in isolated Python environments.

    Args:
        inputs (Boltz2Input): Validated input containing one or more complexes to
            predict structures for.
        config (Boltz2Config): Validated Boltz2 configuration specifying MSA settings,
            refinement parameters, and execution options.

        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        Boltz2Output: Structured output containing:
            - ``structures``: List of ``Structure`` instances, one per input complex
            - Each structure includes coordinates and confidence metrics:
                    confidence_score: Primary ranking score used to select the best
                        structure from multiple samples. For multi-chain complexes, this is
                        ``iptm``; for single chains, this is ``ptm``. Range: 0.0-1.0 (higher
                        is better).

                    ptm: Predicted Template Modeling score measuring overall structural
                        accuracy. Range: 0.0-1.0. Interpretation:

                        - ``> 0.7``: High quality structure
                        - ``0.5-0.7``: Moderate quality
                        - ``< 0.5``: Low confidence

                    iptm: Interface PTM score measuring confidence in inter-chain
                        interfaces and relative orientations. Range: 0.0-1.0. Interpretation:

                        - ``> 0.85``: High confidence in interface
                        - ``0.7-0.85``: Moderate confidence
                        - ``< 0.7``: Low confidence

                    ligand_iptm: Protein-ligand interface PTM score. Only
                        present for complexes containing ligands. Range: 0.0-1.0. Higher values
                        indicate more confident protein-ligand binding predictions.

                    protein_iptm: Protein-protein interface PTM score. Only
                        present for multi-protein complexes. Range: 0.0-1.0. Higher values
                        indicate more confident protein-protein interactions.

                    avg_plddt: Average per-residue confidence (pLDDT)
                        across all residues in the complex. Range: 0-1. Interpretation:

                        - ``> 0.9``: Very high confidence
                        - ``0.7-0.9``: High confidence
                        - ``0.5-0.7``: Low confidence
                        - ``< 0.5``: Very low confidence

                    complex_iplddt: Average pLDDT for interface residues only.
                        Range: 0-1. Useful for assessing confidence specifically in the
                        interaction regions.

                    complex_pde: Average Predicted Distance Error (PDE) in
                        Angstroms across all residue pairs. Lower values indicate more confident
                        relative positioning.

                    complex_ipde: PDE for interface residue pairs only, in
                        Angstroms. Lower values indicate more confident interface geometry.

                    chain_ptm: Individual PTM scores for each chain.
                        Useful for identifying which chains are predicted with high vs. low
                        confidence.

                    chain_pair_iptm: Pairwise ipTM scores between
                        all chain pairs. Shape: ``(num_chains, num_chains)``. Symmetric matrix
                        with diagonal values representing self-interactions.

    See Also:
        - Boltz2 GitHub: https://github.com/jwohlwend/boltz
        - Boltz2 paper: https://www.biorxiv.org/content/10.1101/2025.06.14.659707v1
        - Boltz2 Website: https://boltz.bio/boltz2

    Example:
        >>> inputs = Boltz2Input(complexes=[["MVLSPADKTNVKAAW", "GSSGSSGSS"]])
        >>> config = Boltz2Config(recycling_steps=3, sampling_steps=200, diffusion_samples=1, verbose=True)
        >>> result = run_boltz2(inputs, config)
        >>> print(f"Confidence: {result.structures[0].metrics['confidence_score']:.2f}")

    Note:
        - Boltz2 processes each complex independently and sequentially
        - MSA generation modes:
            - ``use_msa=False``: No MMseqs2 search; caller-supplied MSAs are still used
            - ``use_msa=True`` (default): Use the MMseqs2 homology-search tool for MSA generation
        - Higher ``recycling_steps`` and ``sampling_steps`` improve quality but increase runtime
        - Supports both local and remote MSA search modes when ``use_msa=True``
    """
    base_seed = config.seed if config.seed is not None else config.get_random_int()
    # Advance the seed per complex so duplicate inputs get distinct seeds.
    results = [
        run_boltz2_on_complex(
            config=config,
            sp_complex=comp,
            complex_msas=inputs.msas[dispatch_idx] if inputs.msas else None,
            instance=instance,
            seed=base_seed + dispatch_idx,
        )
        for dispatch_idx, comp in enumerate(
            progress_bar(
                inputs.complexes, desc="Folding structures (Boltz-2)", unit="complex", total=len(inputs.complexes)
            )
        )
    ]
    return Boltz2Output(structures=results)


def run_boltz2_on_complex(
    config: Boltz2Config,
    sp_complex: Any,
    complex_msas: Any = None,
    instance: Any = None,
    seed: int | None = None,
) -> Structure:
    """Run Boltz2 structure prediction on a single complex.

    ``run_boltz2`` calls this function sequentially for each input complex.

    Args:
        config (Boltz2Config): Boltz2 configuration
        sp_complex (Any): Complex instance containing chain information
        complex_msas (Any): Pre-computed ``ComplexMSAs`` for this complex, keyed by
            chain index. When ``paired``, row N of each chain's MSA pairs with row N
            of the other chains.
        instance (Any): Optional ToolInstance for persistent execution
        seed (int | None): Per-complex seed to pass to the standalone. When ``None``,
            falls back to ``config.seed``.
    """
    if seed is None:
        seed = config.seed
    if config.backend == COLABFOLD:
        seed = seed if seed is not None else config.get_random_int()
        return _run_on_colabfold(config, sp_complex, complex_msas, instance, seed)
    if config.verbose:
        logger.info("Using local GPU for Boltz2 structure prediction...")

    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "boltz2_output")
        os.makedirs(output_dir)

        # Honor MSAs whenever present: auto-generated when use_msa=True, or supplied
        # by the caller (always respected regardless of use_msa).
        chain_msa_paths, msa_sent = build_chain_msa_paths(sp_complex, complex_msas, temp_dir, verbose=config.verbose)

        yaml_content = complex_to_yaml(sp_complex.chains, chain_msa_paths=chain_msa_paths)

        input_yaml_path = os.path.join(temp_dir, "boltz2_input.yaml")
        with open(input_yaml_path, "w") as f:
            f.write(yaml_content)

        # Prepare input data for inference script
        input_data = {
            "operation": "predict",
            "input_yaml_path": str(input_yaml_path),
            "output_dir": str(output_dir),
            "recycling_steps": config.recycling_steps,
            "sampling_steps": config.sampling_steps,
            "diffusion_samples": config.diffusion_samples,
            "step_scale": config.step_scale,
            "max_msa_seqs": config.max_msa_seqs,
            "subsample_msa": config.subsample_msa,
            "num_subsampled_msa": BOLTZ2_SUBSAMPLED_ROWS,
            "num_workers": config.num_workers,
            "device": config.device,
            "verbose": config.verbose,
            "seed": seed,
            "include_pae_matrix": config.include_pae_matrix,
        }

        # Call the inference script
        output_data = ToolInstance.dispatch(
            "boltz2",
            input_data,
            instance=instance,
            config=config,
        )

        cif_output = output_data["structure_cif_output"]
        formatted_metrics = output_data["metrics"]

    # Extract metrics
    metrics_dict: dict[str, Any] = {
        "confidence_score": float(formatted_metrics["confidence_score"]),
        "ptm": float(formatted_metrics["ptm"]),
        "iptm": float(formatted_metrics["iptm"]),
        # Boltz-2's confidence JSON pluralizes these; the rest of the repo follows AlphaFold 3's spelling.
        "chain_ptm": formatted_metrics["chains_ptm"],
        "chain_pair_iptm": formatted_metrics["pair_chains_iptm"],
        "avg_pae": float(formatted_metrics["avg_pae"]),
        "pae": formatted_metrics["pae"],
    }
    for metric in ("ligand_iptm", "protein_iptm", "complex_iplddt", "complex_pde", "complex_ipde"):
        if metric in formatted_metrics:
            metrics_dict[metric] = float(formatted_metrics[metric])
    # Boltz-2 calls the complex-wide mean pLDDT `complex_plddt`; every other tool here calls it `avg_plddt`.
    if "complex_plddt" in formatted_metrics:
        metrics_dict["avg_plddt"] = float(formatted_metrics["complex_plddt"])

    structure = Structure(
        structure=cif_output,
        b_factor_type=BFactorType.PLDDT,
        metrics=Boltz2Metrics(**metrics_dict),
        source="boltz2-prediction",
    )
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        msa_subsampling=boltz2_msa_subsampling(max_msa_seqs=config.max_msa_seqs, subsample_msa=config.subsample_msa),
    )


def _row_key(row: str) -> str:
    """Normalize an MSA row the way Boltz-2 deduplicates it: uppercase residues with gaps removed."""
    return row.replace("-", "").upper()


def _colabfold_msas(rows: list[Boltz2ChainRows], max_msa_seqs: int) -> dict[int, InlineMSA]:
    """Build inline MSAs for a ``cf-af3`` job, truncated to match Boltz-2's deduplication rule.

    Keeps the first ``max_msa_seqs`` distinct rows across each chain's base and depth alignments.
    Paired base rows go in the paired slot for positional pairing; the query and depth rows go in
    the unpaired slot.
    """
    msas: dict[int, InlineMSA] = {}
    for chain in rows:
        # A repeated or all-gap row stays in place (cf-af3 drops it, as Boltz-2 does) and does not count.
        seen: set[str] = set()
        base = chain.base
        for index, row in enumerate(chain.base):
            key = _row_key(row)
            if not key or key in seen:
                continue
            if len(seen) == max_msa_seqs:
                base = chain.base[:index]
                break
            seen.add(key)
        depth = []
        for row in chain.depth:
            key = _row_key(row)
            if key and key not in seen and len(seen) < max_msa_seqs:
                seen.add(key)
                depth.append(row)
        if chain.pairs:
            msas[chain.chain.index] = InlineMSA(unpaired=[base[0], *depth], paired=base)
        else:
            msas[chain.chain.index] = InlineMSA(unpaired=[*base, *depth])
    return msas


def _colabfold_sample_metrics(sample: dict[str, Any], include_pae_matrix: bool) -> dict[str, Any]:
    """Return Boltz-2's metrics for one ``cf-af3`` sample."""
    fold = colabfold_metrics(sample["confidences"], sample["summary"])
    plddt = fold["plddt"]
    multichain = len(fold["chain_ptm"]) > 1
    iptm = fold["iptm"] if fold["iptm"] is not None else 0.0
    metrics: dict[str, Any] = {
        # Boltz-2's own: four parts complex pLDDT to one part ipTM, or pTM for a single chain.
        "confidence_score": (4 * plddt + (iptm if multichain else fold["ptm"])) / 5,
        "ptm": fold["ptm"],
        "iptm": iptm,
        "chain_ptm": fold["chain_ptm"],
        "chain_pair_iptm": fold["chain_pair_iptm"],
        "avg_pae": fold["avg_pae"],
        "avg_plddt": plddt,
    }
    if include_pae_matrix:
        metrics["pae"] = fold["pae"]
    for metric in ("complex_pde", "complex_ipde"):
        if fold.get(metric) is not None:
            metrics[metric] = fold[metric]
    return metrics


def _run_on_colabfold(
    config: Boltz2Config, sp_complex: Complex, complex_msas: ComplexMSAs | None, instance: Any, seed: int
) -> Structure:
    """Fold one complex via ``cf-af3 --model=boltz2`` and return the top-ranked :class:`Structure`.

    Sends the same per-chain MSA rows as the reference backend (:func:`boltz2_chain_rows`),
    inlined in the job JSON.
    """
    rows = boltz2_chain_rows(sp_complex, complex_msas)
    job = colabfold_job(sp_complex, "boltz2", [seed], _colabfold_msas(rows, config.max_msa_seqs))
    result = ToolInstance.dispatch(
        "boltz2",
        {
            "job": job,
            "device": config.device,
            "seed": seed,
            "recycling_steps": config.recycling_steps,
            "sampling_steps": config.sampling_steps,
            "diffusion_samples": config.diffusion_samples,
            "step_scale": config.step_scale,
            "subsample_msa": config.subsample_msa,
            "num_subsampled_msa": BOLTZ2_SUBSAMPLED_ROWS,
        },
        instance=instance,
        config=config,
    )
    # The best sample by Boltz-2's own confidence score, as the reference keeps: cf-af3 ranks by AlphaFold 3's.
    sample, metrics = max(
        ((sample, _colabfold_sample_metrics(sample, config.include_pae_matrix)) for sample in result["samples"]),
        key=lambda scored: scored[1]["confidence_score"],
    )
    structure = Structure(
        structure=sample["structure"],
        b_factor_type=BFactorType.PLDDT,
        metrics=Boltz2Metrics(**metrics),
        source="boltz2-prediction",
    )
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent={chain.chain.index: chain.sent for chain in rows},
        msa_subsampling=boltz2_msa_subsampling(max_msa_seqs=config.max_msa_seqs, subsample_msa=config.subsample_msa),
    )
