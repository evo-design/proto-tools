"""proto_tools/tools/structure_prediction/esmfold2/esmfold2.py.

All-atom biomolecular complex structure prediction using ESMFold2 from Biohub.
"""

from logging import getLogger
from typing import Any, ClassVar, Literal, cast

from pydantic import model_validator

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.entities.structures import BFactorType, MSASubsampling, Structure
from proto_tools.tools.structure_prediction.msa_plan import (
    SentMSA,
    chain_base_rows,
    protein_chain_msas,
    unpaired_depth_rows,
)
from proto_tools.tools.structure_prediction.prediction_job import a3m_text, colabfold_fold_metrics, colabfold_job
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
from proto_tools.utils import PROTEIN_AMINO_ACIDS, ConfigField, ToolInstance, extract_msa_sequences
from proto_tools.utils.device import parse_device_string
from proto_tools.utils.progress import progress_bar
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = getLogger(__name__)

# MSA rows ESMFold2 randomly keeps per loop; passed to fold() as msa_max_depth.
ESMFOLD2_MSA_MAX_DEPTH = 1024
# Samples cf-ef2 folds at once.
COLABFOLD_MAX_SAMPLES = 64
_FAST_REASON = "proto-tools sends no MSA to esmfold2-fast, a single-sequence checkpoint"
# Selenomethionine, which cf-ef2's job reader refuses rather than folding as methionine.
_UNSUPPORTED_MODIFICATION = "MSE"


# ============================================================================
# Data Models
# ============================================================================
# Input:
class ESMFold2Input(StructurePredictionInput):
    """Input object for ESMFold2 all-atom complex structure prediction.

    Inherits from ``StructurePredictionInput``. Supports proteins, DNA, RNA, and
    small-molecule ligands (CCD codes or SMILES) in arbitrary combinations,
    optionally with chain-level modifications.

    Attributes:
        complexes (list[Complex]): List of biomolecular complexes to fold.
            Inherited from ``StructurePredictionInput``.
        msas (list[ComplexMSAs] | None): Pre-computed MSAs, one
            entry per complex. Each entry is a ``ComplexMSAs`` (per-chain MSAs keyed by
            chain index); ``paired=True`` marks rows taxonomy-aligned across chains. Populated by ``Config.preprocess()`` or supplied
            directly. Only consumed when ``Config.model_checkpoint == "esmfold2"``.
            Default: ``None``.
    """

    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]] = {"protein", "dna", "rna", "ligand"}
    ALLOWS_CHAIN_MODIFICATIONS = True


class ESMFold2Metrics(Metrics):
    """Per-structure metrics emitted by ESMFold2 prediction.

    Metrics documented in ``metric_spec``:
        plddt (float): Mean per-residue predicted LDDT confidence. Always present.
        ptm (float): Predicted Template Modeling score. Always present.
        iptm (float): Interface predicted TM-score. Depends on complex composition
            (multi-chain only).
        avg_pae (float): Mean of the per-token PAE matrix in angstroms.
            Always present.
        pae (list[list[float]]): Full per-token PAE matrix in angstroms.
            Present when ``include_pae_matrix=True``.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "plddt": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "ptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "iptm": {
            "availability": "depends on complex composition",
            "type": "float",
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
    }
    primary_metric: str | None = "plddt"


# Output:
class ESMFold2Output(StructurePredictionOutput):
    """ESMFold2 prediction output.

    Attributes:
        structures (list[Structure]): Predicted structures, each carrying an
            :class:`ESMFold2Metrics` instance on ``.metrics``.
    """


# Config:
class ESMFold2Config(MSAStructurePredictionConfig):
    """Configuration for ESMFold2 structure prediction.

    Two checkpoints are exposed:

    - ``esmfold2-fast`` (default): inference-optimized single-sequence variant.
    - ``esmfold2``: MSA-capable larger variant; pass ``use_msa=True`` (or
      supply pre-computed ``msas`` on the input) to enable MSA conditioning.

    Inherits from ``MSAStructurePredictionConfig``. Combining
    ``model_checkpoint='esmfold2-fast'`` with ``use_msa=True`` raises in the
    validator since the fast variant is single-sequence.

    Attributes:
        model_checkpoint (Literal["esmfold2", "esmfold2-fast"]): Which ESMFold2
            variant to load. Default ``"esmfold2-fast"``.
        num_loops (int): Iterative refinement loops through the model. Higher =
            more accurate but slower. Default 20 from paper, though fewer loops
            may be needed for monomers.
        num_sampling_steps (int): Diffusion sampling steps for the structure
            module. Higher = more refined but slower. Default 100.
        diffusion_samples (int): Independent diffusion samples per complex; the
            highest-pLDDT sample is returned. Higher = better quality but slower.
            Default 1.
        step_scale (float | None): Diffusion step size override (typical range
            1.0 to 2.0). Lower values produce more sample diversity. ``None``
            uses the upstream sampler default. Default ``None``.
        noise_scale (float | None): Diffusion noise scale override. ``None``
            uses the upstream sampler default. Default ``None``.
        max_inference_sigma (float | None): Maximum sigma value for the
            diffusion sampler. ``None`` uses the upstream default (256.0).
            Default ``None``.
        early_exit (bool): Exit refinement loops early when convergence is
            detected. Default ``False``.
        use_msa (bool): Whether to generate MSAs for protein chains via
            MMseqs2 homology search. Only valid with ``model_checkpoint='esmfold2'``.
            Supplied MSAs are always used and override ``use_msa=False``.
            Default ``False``.
        pair_heterocomplex_msas (bool): Whether heterocomplex protein chains
            should use taxonomy-paired MSA generation. Inherited. Default:
            ``True``.
        msa_search_config (Mmseqs2HomologySearchConfig | None): Configuration for
            MMseqs2 homology search (MSA generation). Only used when ``use_msa=True``.
            Inherited. Default: ``None``.
        device (str): Device to run the model on. Default ``"cuda"``. Inherited.
        include_pae_matrix (bool): Attach the full per-token PAE matrix to
            metrics (``avg_pae`` is always emitted). Default ``False``. Inherited.
        timeout (int | None): Maximum execution time in seconds. ``None`` waits
            indefinitely. Default 1200.
    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, COLABFOLD: {"cuda", "mps"}}

    model_checkpoint: Literal["esmfold2", "esmfold2-fast"] = ConfigField(
        title="Model Checkpoint",
        default="esmfold2-fast",
        description="'esmfold2' is the larger MSA-capable variant; 'esmfold2-fast' is single-sequence and faster.",
        reload_on_change=True,
    )
    num_loops: int = ConfigField(
        title="Number of Refinement Loops",
        default=20,
        ge=1,
        description="Iterative refinement loops through the model. Higher = more accurate but slower.",
    )
    num_sampling_steps: int = ConfigField(
        title="Number of Sampling Steps",
        default=100,
        ge=1,
        description="Diffusion sampling steps for the structure module. Higher = more refined but slower.",
    )
    diffusion_samples: int = ConfigField(
        title="Number of Diffusion Samples",
        default=1,
        ge=1,
        description="Independent diffusion samples per complex; the highest-pLDDT sample is returned.",
    )
    step_scale: float | None = ConfigField(
        title="Step Scale",
        default=None,
        gt=0.0,
        description="Diffusion step size override (typical 1.0-2.0). None uses upstream default; lower = more diversity.",
    )
    noise_scale: float | None = ConfigField(
        title="Noise Scale",
        default=None,
        ge=0.0,
        description="Diffusion noise scale override. None uses the upstream sampler default.",
    )
    max_inference_sigma: float | None = ConfigField(
        title="Max Inference Sigma",
        default=None,
        gt=0.0,
        description="Maximum sigma value for the diffusion sampler. None uses the upstream default (256.0).",
    )
    early_exit: bool = ConfigField(
        title="Early Exit",
        default=False,
        description="Exit refinement loops early when convergence is detected.",
        # No cf-ef2 flag carries it: the port runs every pass asked for.
        backend_incompatible_values={COLABFOLD: (True,)},
    )
    use_msa: bool = ConfigField(
        title="Use MSA",
        default=False,
        description="Generate MSAs via MMseqs2 for protein chains. Only valid with model_checkpoint='esmfold2'.",
    )
    timeout: int | None = ConfigField(
        title="Timeout",
        default=1200,
        ge=1,
        description="Maximum execution time in seconds.",
        include_in_key=False,
    )

    def incompatible_backend_reason(self, backend: str, device: str) -> str | None:
        """Reject unsupported sampler overrides and sample counts above ``cf-ef2``'s batch cap."""
        if backend == COLABFOLD:
            for field in ("step_scale", "noise_scale", "max_inference_sigma"):
                if getattr(self, field) is not None:
                    return (
                        f"{field}={getattr(self, field)} is not implemented for backend 'colabfold', "
                        f"which takes the sampler's scales from the checkpoint"
                    )
            if self.diffusion_samples > COLABFOLD_MAX_SAMPLES:
                return (
                    f"diffusion_samples={self.diffusion_samples} is not implemented for backend 'colabfold', "
                    f"which folds at most {COLABFOLD_MAX_SAMPLES} samples at once"
                )
        return super().incompatible_backend_reason(backend, device)

    def incompatible_input_reason(  # type: ignore[override]
        self, inputs: ESMFold2Input, backend: str, device: str
    ) -> str | None:
        """Reject non-canonical protein residues and ``MSE`` modifications on ``colabfold``'s Metal build.

        Only protein chains are checked: both rules are specific to the port's handling of protein
        residues, so ligands and nucleic acids match across builds.
        """
        if backend == COLABFOLD and parse_device_string(device).kind == "mps":
            for comp_idx, sp_complex in enumerate(inputs.complexes):
                for chain in sp_complex.chains:
                    if not (isinstance(chain, Chain) and chain.entity_type == "protein"):
                        continue
                    # The port maps every residue outside the twenty to one UNKNOWN code, so X is not special.
                    if unknown := sorted(set(chain.sequence) - set(PROTEIN_AMINO_ACIDS)):
                        return (
                            f"complex {comp_idx} carries a residue outside the twenty canonical amino acids "
                            f"({', '.join(unknown)}), which is not implemented for backend 'colabfold' on 'mps', "
                            "whose build maps it to the wrong language-model token; the reference backend needs "
                            "CUDA, so there is no esmfold2 path for such a sequence on Apple silicon"
                        )
                    positions = [
                        mod.position
                        for mod in chain.modifications
                        if mod.modification_code == _UNSUPPORTED_MODIFICATION
                    ]
                    if positions:
                        return (
                            f"complex {comp_idx} carries an {_UNSUPPORTED_MODIFICATION} modification at position "
                            f"{', '.join(str(position) for position in positions)}, which is not implemented for "
                            "backend 'colabfold' on 'mps', whose job reader refuses it rather than folding it as "
                            "methionine; the reference backend needs CUDA, so there is no esmfold2 path for such "
                            "a chain on Apple silicon"
                        )
        return super().incompatible_input_reason(inputs, backend, device)

    @model_validator(mode="after")
    def _validate_msa_compatibility(self) -> "ESMFold2Config":
        """Forbid MSA conditioning with the single-sequence ESMFold2-Fast checkpoint."""
        if self.model_checkpoint == "esmfold2-fast" and self.use_msa:
            raise ValueError(
                "model_checkpoint='esmfold2-fast' does not support MSA conditioning. "
                "Either set model_checkpoint='esmfold2' or use_msa=False."
            )
        return self

    @classmethod
    def minimal(cls, **kwargs: Any) -> "ESMFold2Config":
        """Twenty diffusion sampling steps (default 100), on a checkpoint that matches ``use_msa``.

        The device, seed and placement tests only need the model to load and run, so one
        sample through a short diffusion schedule tests the same thing as the full one.

        Args:
            **kwargs (Any): Field values passed to the config constructor; they take precedence.

        Returns:
            ESMFold2Config: Config with cheap-mode sampling applied.
        """
        if kwargs.get("use_msa"):
            # esmfold2-fast is single-sequence and rejects use_msa=True; the MSA path needs the full model.
            kwargs.setdefault("model_checkpoint", "esmfold2")
        kwargs.setdefault("num_sampling_steps", 20)
        return cast("ESMFold2Config", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for parametrized infra tests and examples."""
    return ESMFold2Input(complexes=["MKTL"])  # type: ignore[list-item]


@tool(
    key="esmfold2-prediction",
    label="ESMFold2 Structure Prediction",
    category="structure_prediction",
    input_class=ESMFold2Input,
    config_class=ESMFold2Config,
    output_class=ESMFold2Output,
    metrics_class=ESMFold2Metrics,
    description="All-atom biomolecular complex structure prediction using ESMFold2 from Biohub.",
    uses_gpu=True,
    device_count="1",
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=1,
    cacheable=True,
    stochastic=True,
)
def run_esmfold2(inputs: ESMFold2Input, config: ESMFold2Config, instance: Any = None) -> ESMFold2Output:
    """Predict all-atom 3D structures of biomolecular complexes using ESMFold2.

    Uses ESMFold2 (Biohub) to fold proteins, DNA, RNA, small-molecule ligands,
    and their complexes. Runs locally via GPU in an isolated subprocess that
    shares the ``biohub_esm`` environment with ESM3 and ESM C.

    The default checkpoint ``esmfold2-fast`` is MSA-free and inference-optimized;
    switch to ``esmfold2`` and set ``use_msa=True`` (or supply pre-computed
    ``msas`` on the input) to use the larger MSA-conditioned variant for
    challenging targets.

    Args:
        inputs (ESMFold2Input): Validated input containing one or more
            biomolecular complexes to fold.
        config (ESMFold2Config): Validated ESMFold2 configuration including
            checkpoint selection, refinement loops, sampling steps, and MSA
            settings.
        instance (Any): Optional ``ToolInstance`` for persistent subprocess
            execution.

    Returns:
        ESMFold2Output: Output containing one ``Structure`` per input complex,
            each carrying an :class:`ESMFold2Metrics` instance on ``.metrics``.

    See Also:
        - ESMFold2 paper (Biohub, 2026): https://biohub.ai/papers/esm_protein.pdf
        - ESMFold2 model card: https://huggingface.co/biohub/ESMFold2
        - ESMFold2-Fast model card: https://huggingface.co/biohub/ESMFold2-Fast
        - upstream package: https://github.com/Biohub/esm

    Example:
        >>> inputs = ESMFold2Input(complexes=[["MVLSPADKTNVKAAW", "GSSGSSGSS"]])
        >>> config = ESMFold2Config(num_loops=20, num_sampling_steps=100)
        >>> result = run_esmfold2(inputs, config)
        >>> print(f"plddt: {result.structures[0].metrics.plddt:.3f}")
    """
    base_seed = config.seed if config.seed is not None else config.get_random_int()
    results = [
        _run_esmfold2_on_complex(
            config=config,
            sp_complex=comp,
            complex_msas=inputs.msas[dispatch_idx] if inputs.msas else None,
            instance=instance,
            seed=base_seed + dispatch_idx,
        )
        for dispatch_idx, comp in enumerate(
            progress_bar(
                inputs.complexes,
                desc="Folding structures (ESMFold2)",
                unit="complex",
                total=len(inputs.complexes),
            )
        )
    ]
    return ESMFold2Output(structures=results)


def _run_esmfold2_on_complex(
    config: ESMFold2Config,
    sp_complex: Any,
    complex_msas: Any = None,
    instance: Any = None,
    seed: int | None = None,
) -> Structure:
    """Fold a single complex via the standalone ESMFold2 worker.

    Args:
        config (ESMFold2Config): Tool configuration.
        sp_complex (Any): The ``Complex`` to fold.
        complex_msas (Any): Pre-computed ``ComplexMSAs`` for this complex,
            keyed by chain index. When ``paired``, rows are row-aligned across
            chains by taxonomy and ``key=<row_idx>`` headers are synthesized to
            engage upstream pair-aware code. Ignored when
            ``config.model_checkpoint == 'esmfold2-fast'``.
        instance (Any): Optional ``ToolInstance`` for persistent subprocess
            execution.
        seed (int | None): Per-complex RNG seed forwarded to the worker.

    Returns:
        Structure: Predicted structure with ``ESMFold2Metrics`` attached.
    """
    if seed is None:
        seed = config.seed
    if config.backend == COLABFOLD:
        seed = seed if seed is not None else config.get_random_int()
        return _run_on_colabfold(config, sp_complex, complex_msas, instance, seed)
    if config.verbose:
        logger.info("Using local GPU for ESMFold2 structure prediction...")

    # Serialize the complex into a JSON-safe payload for the worker.
    chain_ids = resolve_chain_ids(sp_complex.chains)
    chains_payload: list[dict[str, Any]] = [
        _chain_to_payload(chain, chain_id) for chain, chain_id in zip(sp_complex.chains, chain_ids, strict=True)
    ]

    per_chain_msas = complex_msas.per_chain if complex_msas is not None else {}
    unpaired_per_chain = complex_msas.unpaired_per_chain if complex_msas is not None else None
    is_paired = complex_msas is not None and complex_msas.paired

    # MSAs are only meaningful for the MSA-capable checkpoint.
    msa_payload: dict[str, list[str]] | None = None
    unpaired_payload: dict[str, list[str]] | None = None
    if config.model_checkpoint == "esmfold2" and (per_chain_msas or unpaired_per_chain):
        msa_payload = _serialize_msas_for_worker(per_chain_msas)
        # Deep per-chain unpaired MSAs ride after the paired rows as unpaired depth; a chain
        # with only unpaired rows is sent them alone, unpaired.
        if unpaired_per_chain:
            unpaired_payload = _serialize_msas_for_worker(unpaired_per_chain)

    input_data: dict[str, Any] = {
        "operation": "predict",
        "chains": chains_payload,
        "msas": msa_payload,
        "msas_paired": is_paired,
        "unpaired_msas": unpaired_payload,
        "model_checkpoint": config.model_checkpoint,
        # Prediction folds without pair dropout; sending it keeps an inversion worker that has dropout
        # on from being reused here.
        "lm_dropout": 0.0,
        "num_loops": config.num_loops,
        "num_sampling_steps": config.num_sampling_steps,
        "diffusion_samples": config.diffusion_samples,
        "step_scale": config.step_scale,
        "noise_scale": config.noise_scale,
        "max_inference_sigma": config.max_inference_sigma,
        "early_exit": config.early_exit,
        "msa_max_depth": ESMFOLD2_MSA_MAX_DEPTH,
        "include_pae_matrix": config.include_pae_matrix,
        "device": config.device,
        "verbose": config.verbose,
        "seed": seed,
    }

    output_data = ToolInstance.dispatch(
        "esmfold2",
        input_data,
        instance=instance,
        config=config,
    )

    cif_output = output_data["structure_cif_output"]
    formatted_metrics = output_data["metrics"]

    metrics_dict: dict[str, Any] = {
        "plddt": float(formatted_metrics["plddt"]),
        "ptm": float(formatted_metrics["ptm"]),
        "avg_pae": float(formatted_metrics["avg_pae"]),
    }
    if "iptm" in formatted_metrics and formatted_metrics["iptm"] is not None:
        metrics_dict["iptm"] = float(formatted_metrics["iptm"])
    if "pae" in formatted_metrics and formatted_metrics["pae"] is not None:
        metrics_dict["pae"] = formatted_metrics["pae"]

    structure = Structure(
        structure=cif_output,
        b_factor_type=BFactorType.PLDDT,
        metrics=ESMFold2Metrics(**metrics_dict),
        source="esmfold2-prediction",
    )
    msa_sent = _esmfold2_sent_msas(config.model_checkpoint, sp_complex, complex_msas)
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        # fold() draws a fresh random msa_max_depth-row subset (query kept) every loop.
        msa_subsampling=MSASubsampling(mode="stochastic", max_rows=ESMFOLD2_MSA_MAX_DEPTH),
    )


def _colabfold_alignments(
    checkpoint: str, sp_complex: Complex, complex_msas: ComplexMSAs | None
) -> tuple[list[str], dict[int, SentMSA]]:
    """Build per-protein-chain A3M strings for ``cf-ef2`` and return rows sent per chain index.

    ``cf-ef2`` expects one ``--a3m`` file per protein chain in order, so chains without alignments
    receive query-only A3M text. Each aligned chain includes its base alignment plus deduplicated
    unpaired depth rows, matching the reference backend. The single-sequence ``esmfold2-fast``
    checkpoint receives no alignments.
    """
    texts: list[str] = []
    sent: dict[int, SentMSA] = {}
    bundle_paired = complex_msas is not None and complex_msas.paired
    for chain in protein_chain_msas(sp_complex.chains, complex_msas):
        base, unpaired, pairs = chain_base_rows(chain, bundle_paired)
        if checkpoint == "esmfold2-fast":
            if base is not None:
                sent[chain.index] = SentMSA(ignored_reason=_FAST_REASON)
            continue
        if base is None:
            texts.append(a3m_text([chain.chain.sequence]))
            continue
        rows, _ids = extract_msa_sequences(base, 0)
        depth = unpaired_depth_rows(rows, unpaired)
        texts.append(a3m_text([*rows, *(sequence for sequence, _id in depth)]))
        sent[chain.index] = SentMSA(rows=len(rows), unpaired_rows=len(depth), paired=pairs)
    # No chain has an alignment, so the fold reads none: nothing to hand over.
    if not sent:
        return [], sent
    return texts, sent


def _colabfold_sample_metrics(sample: dict[str, Any], include_pae_matrix: bool) -> dict[str, Any]:
    """Return ESMFold2's metrics for one ``cf-ef2`` sample."""
    fold = colabfold_fold_metrics(sample["confidences"], sample["summary"])
    metrics: dict[str, Any] = {"plddt": fold["plddt"], "ptm": fold["ptm"], "avg_pae": fold["avg_pae"]}
    if fold["iptm"] is not None:
        metrics["iptm"] = fold["iptm"]
    if include_pae_matrix:
        metrics["pae"] = fold["pae"]
    return metrics


def _run_on_colabfold(
    config: ESMFold2Config, sp_complex: Complex, complex_msas: ComplexMSAs | None, instance: Any, seed: int
) -> Structure:
    """Fold one complex via ``cf-ef2`` and return the highest-pLDDT :class:`Structure`.

    Passes the same MSA rows as the reference backend via separate A3M files.
    """
    texts, msa_sent = _colabfold_alignments(config.model_checkpoint, sp_complex, complex_msas)
    # Metal's cf-ef2 refuses a job carrying its own alignments, so the job goes over with none.
    job = colabfold_job(sp_complex, "esmfold2", [seed], {})
    result = ToolInstance.dispatch(
        "esmfold2",
        {
            "job": job,
            "device": config.device,
            "seed": seed,
            "model_checkpoint": config.model_checkpoint,
            "num_loops": config.num_loops,
            "num_sampling_steps": config.num_sampling_steps,
            "diffusion_samples": config.diffusion_samples,
            "msa_max_depth": ESMFOLD2_MSA_MAX_DEPTH,
            "a3m": texts,
        },
        instance=instance,
        config=config,
    )
    # The highest-pLDDT sample, as the reference keeps: cf-ef2's own --out pick weighs ipTM and pTM.
    sample, metrics = max(
        ((sample, _colabfold_sample_metrics(sample, config.include_pae_matrix)) for sample in result["samples"]),
        key=lambda scored: scored[1]["plddt"],
    )
    structure = Structure(
        structure=sample["structure"],
        b_factor_type=BFactorType.PLDDT,
        metrics=ESMFold2Metrics(**metrics),
        source="esmfold2-prediction",
    )
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        # fold() draws a fresh random msa_max_depth-row subset (query kept) every loop.
        msa_subsampling=MSASubsampling(mode="stochastic", max_rows=ESMFOLD2_MSA_MAX_DEPTH),
    )


def _esmfold2_sent_msas(checkpoint: str, sp_complex: Complex, complex_msas: ComplexMSAs | None) -> dict[int, SentMSA]:
    """The rows the ESMFold2 worker folds per protein chain.

    No MSA payload is built for the single-sequence ``esmfold2-fast``. Otherwise the worker sends a
    chain's primary rows with its deep unpaired rows appended (de-duplicated) beneath them, or a
    chain's unpaired rows alone, unpaired, when it has no primary alignment.
    """
    sent: dict[int, SentMSA] = {}
    bundle_paired = complex_msas is not None and complex_msas.paired
    for chain in protein_chain_msas(sp_complex.chains, complex_msas):
        base, unpaired, pairs = chain_base_rows(chain, bundle_paired)
        if base is None:
            continue
        if checkpoint == "esmfold2-fast":
            sent[chain.index] = SentMSA(ignored_reason=_FAST_REASON)
            continue
        rows, _ids = extract_msa_sequences(base, 0)
        depth = unpaired_depth_rows(rows, unpaired)
        sent[chain.index] = SentMSA(rows=len(rows), unpaired_rows=len(depth), paired=pairs)
    return sent


def _chain_to_payload(chain: Any, chain_id: str) -> dict[str, Any]:
    """Serialize a Complex chain (Chain or Fragment) into a JSON-safe dict for the worker.

    ``chain_id`` is the resolved chain label (see ``resolve_chain_ids``) the
    worker uses for the upstream input and that downstream selection keys on.
    """
    from proto_tools.entities.ligands import Fragment

    if isinstance(chain, Fragment):
        # Prefer CCD when available; fall back to SMILES.
        payload: dict[str, Any] = {"entity_type": "ligand", "id": chain_id}
        if chain.ccd_code:
            payload["ccd_code"] = chain.ccd_code
        else:
            payload["smiles"] = chain.smiles
        return payload
    payload = {
        "id": chain_id,
        "entity_type": chain.entity_type,
        "sequence": chain.sequence,
    }
    # Optional chain-level modifications (1-indexed positions + CCD residue codes).
    mods = getattr(chain, "modifications", None)
    if mods:
        payload["modifications"] = [{"position": m.position, "ccd_code": m.modification_code} for m in mods]
    return payload


def _serialize_msas_for_worker(complex_msas: dict[int, Any]) -> dict[str, list[str]]:
    """Convert per-chain MSAs into row-ordered sequence lists keyed by chain index (as str)."""
    from proto_tools.utils import extract_msa_sequences

    serialized: dict[str, list[str]] = {}
    for chain_idx, msa in complex_msas.items():
        aligned, _ids = extract_msa_sequences(msa, query_index=0)
        serialized[str(chain_idx)] = list(aligned)
    return serialized
