"""proto_tools/tools/structure_prediction/rf3/rf3_prediction.py.

All-atom structure prediction with RoseTTAFold3 (RF3).
"""

import os
import tempfile
from logging import getLogger
from typing import Any, ClassVar, cast

import numpy as np
from pydantic import model_validator

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.entities.structures import BFactorType, MSASubsampling, Structure
from proto_tools.tools.structure_prediction.msa_plan import SentMSA
from proto_tools.tools.structure_prediction.prediction_job import (
    AF3JobJSON,
    InlineMSA,
    colabfold_job,
    colabfold_metrics,
)
from proto_tools.tools.structure_prediction.rf3.helpers import (
    build_chain_a3m_paths,
    complex_to_rf3_json,
    rf3_chain_msas,
)
from proto_tools.tools.structure_prediction.shared_data_models import (
    MSAStructurePredictionConfig,
    StructurePredictionInput,
    StructurePredictionOutput,
    align_with_input,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField, ToolInstance
from proto_tools.utils.device import parse_device_string
from proto_tools.utils.progress import progress_bar
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = getLogger(__name__)

# MSA rows RF3 randomly keeps per recycle: n_msa in the checkpoint's first validation transform,
# which foundry builds the inference pipeline from.
RF3_N_MSA = 1024


# ============================================================================
# Data Models
# ============================================================================
# Input:
class RF3Input(StructurePredictionInput):
    """Input object for RoseTTAFold3 structure prediction.

    Inherits from ``StructurePredictionInput``.

    Attributes:
        complexes (list[Complex]): List of complexes to predict structures for.
            Inherited from ``StructurePredictionInput``. Each complex can contain
            multiple chains of proteins, DNA, RNA, and/or ligands.
        msas (list[ComplexMSAs] | None): Pre-computed MSAs, one entry per complex.
            Each entry is a ``ComplexMSAs`` (per-chain MSAs keyed by chain index);
            ``paired=True`` marks rows taxonomy-aligned across chains. Populated
            by preprocess() or supplied directly. Default: None.

    Note:
        RF3 supports entity types: ``"protein"``, ``"dna"``, ``"rna"``, and
        ``"ligand"``. Chain modifications (PTMs) are not currently supported by
        this wrapper; upstream RF3 accepts them via inline ``"MTG(PTM)..."``
        syntax, which the proto-tools serializer does not yet emit.
    """

    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]] = {"protein", "dna", "rna", "ligand"}
    ALLOWS_CHAIN_MODIFICATIONS = False


# Metrics:
class RF3Metrics(Metrics):
    """Per-structure metrics emitted by RF3 prediction.

    Metrics documented in ``metric_spec``:
        avg_plddt (float): Overall predicted LDDT in [0, 1]. Always present.
        ptm (float): Predicted TM-score in [0, 1]. Always present.
        iptm (float): Interface predicted TM-score in [0, 1]. Present only for
            multi-chain inputs.
        avg_pae (float): Overall predicted aligned error in Å. Always present.
        pde (float): Overall predicted distance error in Å (RF3-specific).
            Always present.
        ranking_score (float): RF3 composite ranking score
            (``0.8*iptm + 0.2*ptm - 100*has_clash``); used to select the best
            sample. Always present.
        chain_plddt (list[float]): Per-chain mean pLDDT in ``[0, 1]`` (upstream
            carries it under a ``chain_ptm`` key despite the name; see comment in
            ``standalone/inference.py``). Always present.
        chain_pair_pae (list[list[float]]): Symmetric n-by-n chain-pair PAE
            matrix in Å (diagonal 0.0). Always present.
        chain_pair_pae_min (list[list[float]]): Symmetric n-by-n per-pair
            minimum-PAE matrix in Å. Always present.
        chain_pair_pde (list[list[float]]): Symmetric n-by-n chain-pair PDE
            matrix in Å (diagonal 0.0). Always present.
        chain_pair_pde_min (list[list[float]]): Per-pair minimum-PDE aggregate
            in Å. Always present.
        has_clash (bool): True if the predicted structure contains atom clashes.
            Always present.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "avg_plddt": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "ptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "iptm": {
            "availability": "multi-chain input only",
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
        "pde": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 32.0,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "ranking_score": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "better_values_are": "higher",
        },
        "chain_plddt": {
            "availability": "always",
            "type": "list[float]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "chain_pair_pae": {
            "availability": "always (empty list for single-chain inputs)",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 32.0,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "chain_pair_pae_min": {
            "availability": "always (empty list for single-chain inputs)",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 32.0,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "chain_pair_pde": {
            "availability": "always (empty list for single-chain inputs)",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 32.0,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "chain_pair_pde_min": {
            "availability": "always (empty list for single-chain inputs)",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 32.0,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "has_clash": {
            "availability": "always",
            "type": "bool",
            "min": None,
            "max": None,
            "better_values_are": "lower",
        },
    }
    primary_metric: str | None = "ranking_score"


# Output:
class RF3Output(StructurePredictionOutput):
    """RF3 prediction output.

    Attributes:
        structures (list[Structure]): Predicted structures, each carrying a
            :class:`RF3Metrics` instance on ``.metrics``.
    """


# Config:
class RF3Config(MSAStructurePredictionConfig):
    """Configuration object for RoseTTAFold3 structure prediction.

    Inherits from ``MSAStructurePredictionConfig``. The inherited
    ``include_pae_matrix`` flag is rejected: RF3 emits only chain-pair PAE
    aggregates and an ``avg_pae`` scalar, never a per-token LxL matrix.

    RF3's template/conformer-conditioning settings and ``add_missing_atoms`` act on
    input atomic coordinates; this wrapper sends only sequences, SMILES, and CCD
    codes, so they would be no-ops and are not exposed.

    Attributes:
        n_recycles (int): Iterative refinement passes through the network.
            Higher = more accurate but slower. Default 10 (upstream default).
        diffusion_batch_size (int): Independent diffusion samples drawn per
            complex; the best by ``ranking_score`` is returned. Default 5.
        num_steps (int): Denoising steps in the diffusion process. Default 50.
        cyclic_chains (list[str]): Chain IDs (e.g. ``["A"]``) to mark as
            cyclic. Default ``[]``.
        use_msa (bool): Generate MSAs for protein chains via MMseqs2 homology
            search. Supplied MSAs are always used and override ``use_msa=False``.
            Inherited from ``MSAStructurePredictionConfig``. Default True.
        msa_search_config (Mmseqs2HomologySearchConfig | None): Inherited.
            Default ``None``.
        pair_heterocomplex_msas (bool): Use taxonomy-paired MSA generation for
            heterocomplex protein chains. Inherited. Default ``True``.
        include_pae_matrix (bool): Inherited. **Must remain False** for RF3
            (no per-token PAE matrix is emitted).
        device (str): ``"cuda"`` or ``"cpu"``. Inherited. Default ``"cuda"``.
        verbose (int): Verbosity level (0=quiet, 1=info, 2=debug, 3=raw subprocess
            stderr). Inherited from ``BaseConfig``. Default ``0``.
        seed (int | None): Inherited. Default ``None``.
        timeout (int | None): Maximum execution time in seconds. RF3 is
            heavier than Boltz2; the default is set accordingly. Default 1800.
    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, COLABFOLD: {"cuda", "mps"}}

    n_recycles: int = ConfigField(
        title="Number of Recycles",
        default=10,
        ge=1,
        description="Iterative refinement passes through the network. Higher = more accurate but slower.",
    )
    diffusion_batch_size: int = ConfigField(
        title="Diffusion Batch Size",
        default=5,
        ge=1,
        description="Independent diffusion samples per complex; the best by ranking_score is kept.",
    )
    num_steps: int = ConfigField(
        title="Number of Diffusion Steps",
        default=50,
        ge=1,
        description="Denoising steps in the diffusion process. Higher = more refined but slower.",
    )
    cyclic_chains: list[str] = ConfigField(
        title="Cyclic Chains",
        default_factory=list,
        description="Chain IDs (e.g. ['A']) to mark as cyclic.",
    )
    timeout: int | None = ConfigField(
        title="Timeout",
        default=1800,
        ge=1,
        description="Maximum execution time in seconds. RF3 is heavier than Boltz2; default is set accordingly.",
        include_in_key=False,
    )

    @model_validator(mode="after")
    def reject_pae_matrix(self) -> "RF3Config":
        """RF3 emits no per-token PAE matrix; reject any non-default ``include_pae_matrix``."""
        if self.include_pae_matrix:
            raise ValueError(
                "'include_pae_matrix' is not supported by RF3 - upstream emits only chain-pair PAE "
                "aggregates and an avg_pae scalar, never a per-token LxL matrix."
            )
        return self

    def incompatible_backend_reason(self, backend: str, device: str) -> str | None:
        """Reject cyclic chains on ``colabfold``'s Metal build, and ``num_steps < 2`` on both.

        The CUDA build folds head-to-tail chains from colabfold-binaries 0.3.4; the Metal build
        pins an older ``colabfold-cpp`` that has no cyclic featuriser at all. An unresolved
        ``device`` is not yet known to be Metal, so the refusal lands at dispatch instead.
        """
        if backend == COLABFOLD and self.cyclic_chains and parse_device_string(device).kind == "mps":
            return (
                f"cyclic_chains={self.cyclic_chains} is not implemented for backend 'colabfold' on its Metal "
                "build, which folds no head-to-tail cyclic chains"
            )
        if backend == COLABFOLD and self.num_steps < 2:
            return (
                f"num_steps={self.num_steps} is not implemented for backend 'colabfold', "
                "which takes at least one denoising step (two noise levels)"
            )
        return super().incompatible_backend_reason(backend, device)

    @classmethod
    def minimal(cls, **kwargs: Any) -> "RF3Config":
        """One diffusion sample over 20 steps and one recycle (defaults: 5, 50, 10).

        The device, seed and placement tests only need the model to load and run, so one
        sample through a short diffusion schedule tests the same thing as the full one.

        Args:
            **kwargs (Any): Field values passed to the config constructor; they take precedence.

        Returns:
            RF3Config: Config with cheap-mode sampling applied.
        """
        kwargs.setdefault("n_recycles", 1)
        kwargs.setdefault("diffusion_batch_size", 1)
        kwargs.setdefault("num_steps", 20)
        return cast("RF3Config", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return RF3Input(complexes=["MKTL"])  # type: ignore[list-item]


@tool(
    key="rf3-prediction",
    label="RoseTTAFold3 Structure Prediction",
    category="structure_prediction",
    input_class=RF3Input,
    config_class=RF3Config,
    output_class=RF3Output,
    metrics_class=RF3Metrics,
    description="All-atom structure prediction with explicit chirality (RoseTTAFold3)",
    uses_gpu=True,
    device_count="1-2",
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=1,
    cacheable=True,
    stochastic=True,
)
def run_rf3_prediction(inputs: RF3Input, config: RF3Config, instance: Any = None) -> RF3Output:
    """Predict 3D structures with RoseTTAFold3.

    RF3 is a diffusion-based all-atom predictor from the Baker/DiMaio labs (IPD,
    UW) supporting proteins, DNA, RNA, and small-molecule ligands. It runs via
    local GPU execution in an isolated micromamba environment.

    Args:
        inputs (RF3Input): Validated input containing one or more complexes to
            predict structures for.
        config (RF3Config): Validated RF3 configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        RF3Output: ``structures`` is a list of :class:`Structure` instances,
            one per input complex, each carrying an :class:`RF3Metrics`.

    See Also:
        - RF3 Foundry: https://github.com/RosettaCommons/foundry/tree/production/models/rf3
        - RF3 preprint: https://www.biorxiv.org/content/10.1101/2025.08.14.670328v2

    Example:
        >>> result = run_rf3_prediction(RF3Input(complexes=["MKTL"]))
        >>> print(f"ranking_score: {result.structures[0].metrics.ranking_score:.2f}")

    Note:
        - RF3 processes complexes sequentially.
        - ``stochastic=True``: ``config.seed`` is advanced per-complex so duplicate
          inputs in one batch get distinct seeds.
        - The inherited ``include_pae_matrix`` flag is rejected; RF3 emits only
          chain-pair PAE aggregates and an ``avg_pae`` scalar.
    """
    base_seed = config.seed if config.seed is not None else config.get_random_int()
    # Advance the seed per complex so duplicate inputs get distinct seeds.
    results = [
        run_rf3_prediction_on_complex(
            config=config,
            sp_complex=comp,
            complex_msas=inputs.msas[dispatch_idx] if inputs.msas else None,
            instance=instance,
            seed=base_seed + dispatch_idx,
        )
        for dispatch_idx, comp in enumerate(
            progress_bar(inputs.complexes, desc="Folding structures (RF3)", unit="complex", total=len(inputs.complexes))
        )
    ]
    return RF3Output(structures=results)


def run_rf3_prediction_on_complex(
    config: RF3Config,
    sp_complex: Any,
    complex_msas: Any = None,
    instance: Any = None,
    seed: int | None = None,
) -> Structure:
    """Run RF3 structure prediction on a single complex.

    Args:
        config (RF3Config): RF3 configuration.
        sp_complex (Any): Complex instance containing chain information.
        complex_msas (Any): Pre-computed ``ComplexMSAs`` for this complex, keyed
            by chain index. When ``paired``, row N of each chain's MSA pairs
            with row N of the other chains.
        instance (Any): Optional ToolInstance for persistent execution.
        seed (int | None): Per-complex seed to pass to the standalone. When
            ``None``, falls back to ``config.seed``.

    Returns:
        Structure: Predicted structure with RF3 metrics on ``.metrics``.
    """
    if seed is None:
        seed = config.seed
    if config.backend == COLABFOLD:
        seed = seed if seed is not None else config.get_random_int()
        return _run_on_colabfold(config, sp_complex, complex_msas, instance, seed)
    if config.verbose:
        logger.info("Using local GPU for RF3 structure prediction...")

    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "rf3_output")
        os.makedirs(output_dir)

        # Honor MSAs whenever present: auto-generated when use_msa=True, or supplied by the caller (always respected regardless of use_msa).
        chain_msa_paths, msa_sent = build_chain_a3m_paths(sp_complex, complex_msas, temp_dir, verbose=config.verbose)

        json_payload = complex_to_rf3_json(
            sp_complex.chains,
            name="complex",
            chain_msa_paths=chain_msa_paths,
        )

        input_json_path = os.path.join(temp_dir, "rf3_input.json")
        with open(input_json_path, "w") as f:
            f.write(json_payload)

        input_data = {
            "operation": "predict",
            "input_json_path": str(input_json_path),
            "output_dir": str(output_dir),
            "device": config.device,
            "n_recycles": config.n_recycles,
            "diffusion_batch_size": config.diffusion_batch_size,
            "num_steps": config.num_steps,
            "cyclic_chains": list(config.cyclic_chains),
            "seed": seed,
            "verbose": config.verbose,
        }

        output_data = ToolInstance.dispatch(
            "rf3",
            input_data,
            instance=instance,
            config=config,
        )

        cif_output = output_data["structure_cif_output"]
        raw_metrics = output_data["metrics"]

    # All metrics are always populated except iptm (multi-chain only).
    metrics_kwargs: dict[str, Any] = {
        "avg_plddt": float(raw_metrics["avg_plddt"]),
        "ptm": float(raw_metrics["ptm"]),
        "avg_pae": float(raw_metrics["avg_pae"]),
        "pde": float(raw_metrics["pde"]),
        "ranking_score": float(raw_metrics["ranking_score"]),
        # The worker mirrors upstream's `chain_ptm` key, which carries pLDDT rather than pTM.
        "chain_plddt": raw_metrics["chain_ptm"],
        "chain_pair_pae": raw_metrics["chain_pair_pae"],
        "chain_pair_pae_min": raw_metrics["chain_pair_pae_min"],
        "chain_pair_pde": raw_metrics["chain_pair_pde"],
        "chain_pair_pde_min": raw_metrics["chain_pair_pde_min"],
        "has_clash": bool(raw_metrics["has_clash"]),
    }
    if "iptm" in raw_metrics:
        metrics_kwargs["iptm"] = float(raw_metrics["iptm"])

    structure = Structure(
        structure=cif_output,
        # annotate_b_factor_with_plddt writes pLDDT on 0-1 (like avg_plddt), not 0-100.
        b_factor_type=BFactorType.NORMALIZED_PLDDT,
        metrics=RF3Metrics(**metrics_kwargs),
        source="rf3-prediction",
    )
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        msa_subsampling=MSASubsampling(mode="stochastic", max_rows=RF3_N_MSA),
    )


def colabfold_rf3_job(
    sp_complex: Any, complex_msas: Any, name: str, seed: int, cyclic_chains: list[str] | None = None
) -> tuple[AF3JobJSON, dict[int, SentMSA]]:
    """Build a ``cf-af3`` job with inline MSAs matching the reference RF3 backend.

    All rows go in the unpaired slot because ``cf-af3`` does not pair rows by ``TaxID=``.

    Cyclic chains travel as the job's own ``cyclicChains``, which is how ``cf-af3`` takes them;
    the reference backend passes the same setting to RF3 as a Hydra override instead. Both name
    chains by the ids :func:`resolve_chain_ids` assigns, so a given id means one chain on either
    backend. Upstream tells RF3 of a ring twice, wrapping the residue offsets and bonding the
    first residue's ``N`` to the last residue's ``C``, which is what ``rf3.data.cyclic_transform``
    does on the reference path.

    Args:
        sp_complex (Any): Target complex.
        complex_msas (Any): Pre-computed ``ComplexMSAs``, if any.
        name (str): Job name.
        seed (int): Random seed.
        cyclic_chains (list[str] | None): Chain IDs to fold head-to-tail, or ``None`` for none.

    Returns:
        tuple[AF3JobJSON, dict[int, SentMSA]]: Job dict and rows sent per protein chain index.
    """
    chains = rf3_chain_msas(sp_complex, complex_msas) if complex_msas is not None else []
    msas = {chain.index: InlineMSA(unpaired=chain.msa.to_a3m_string().split("\n")[1::2]) for chain in chains}
    sent = {chain.index: SentMSA(rows=len(chain.msa)) for chain in chains}
    job = colabfold_job(sp_complex, name, [seed], msas)
    if cyclic_chains:
        job["cyclicChains"] = list(cyclic_chains)
    return job, sent


def _chain_pair_error(error: np.ndarray, chains: np.ndarray, order: list[str], reduce: Any) -> list[list[float]]:
    """Aggregate a token-pair error matrix across each pair of chains in RF3's symmetric format.

    Combines both directions (chain ``i`` to ``j`` and ``j`` to ``i``) with a zero diagonal.
    Returns an empty list for single-chain complexes.
    """
    if len(order) < 2:
        return []
    result = np.zeros((len(order), len(order)))
    for i, first in enumerate(order):
        for j in range(i + 1, len(order)):
            a, b = chains == first, chains == order[j]
            both = np.concatenate([error[np.ix_(a, b)].ravel(), error[np.ix_(b, a)].ravel()])
            result[i, j] = result[j, i] = round(float(reduce(both)), 2)
    matrix: list[list[float]] = result.tolist()
    return matrix


def _colabfold_sample_metrics(sample: dict[str, Any]) -> dict[str, Any]:
    """Convert a ``cf-af3`` sample's confidence outputs into RF3's metric definitions.

    Recomputes RF3-specific aggregates from the PAE/PDE matrices: ranking score without a disorder
    term (single-chain ipTM = 0), ``chain_plddt`` as per-chain pLDDT on 0-1, and chains sorted by ID.
    """
    confidences, summary = sample["confidences"], sample["summary"]
    fold = colabfold_metrics(confidences, summary)
    pae = np.asarray(confidences["pae"], dtype=np.float64)
    pde = np.asarray(confidences["pde"], dtype=np.float64)
    chains = np.asarray(confidences["token_chain_ids"])
    chain_plddt = dict(zip(summary["chain_ids"], fold["chain_plddt"], strict=True))
    order = sorted(chain_plddt)
    multichain = len(order) > 1 and fold["iptm"] is not None
    metrics: dict[str, Any] = {
        "avg_plddt": round(fold["plddt"], 4),
        "ptm": fold["ptm"],
        "avg_pae": round(float(pae.mean()), 4),
        "pde": round(float(pde.mean()), 4),
        "ranking_score": round(
            0.8 * (fold["iptm"] if multichain else 0.0) + 0.2 * fold["ptm"] - 100 * fold["has_clash"], 4
        ),
        "chain_plddt": [round(chain_plddt[chain], 2) for chain in order],
        "chain_pair_pae": _chain_pair_error(pae, chains, order, np.mean),
        "chain_pair_pae_min": _chain_pair_error(pae, chains, order, np.min),
        "chain_pair_pde": _chain_pair_error(pde, chains, order, np.mean),
        "chain_pair_pde_min": _chain_pair_error(pde, chains, order, np.min),
        "has_clash": fold["has_clash"],
    }
    if multichain:
        metrics["iptm"] = fold["iptm"]
    return metrics


def _run_on_colabfold(config: RF3Config, sp_complex: Any, complex_msas: Any, instance: Any, seed: int) -> Structure:
    """Fold one complex via ``cf-af3 --model=rosettafold3`` and return the top-ranked :class:`Structure`."""
    job, msa_sent = colabfold_rf3_job(sp_complex, complex_msas, "complex", seed, list(config.cyclic_chains))
    result = ToolInstance.dispatch(
        "rf3",
        {
            "job": job,
            "device": config.device,
            "seed": seed,
            "n_recycles": config.n_recycles,
            "diffusion_batch_size": config.diffusion_batch_size,
            "num_steps": config.num_steps,
        },
        instance=instance,
        config=config,
    )
    # The best sample by RF3's own ranking score, as the reference keeps: cf-af3 ranks by AlphaFold 3's.
    sample, metrics = max(
        ((sample, _colabfold_sample_metrics(sample)) for sample in result["samples"]),
        key=lambda scored: scored[1]["ranking_score"],
    )
    structure = Structure(
        structure=sample["structure"],
        # cf-af3 writes pLDDT on 0 to 100 in the B-factor column, where RF3 writes 0 to 1.
        b_factor_type=BFactorType.PLDDT,
        metrics=RF3Metrics(**metrics),
        source="rf3-prediction",
    )
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        msa_subsampling=MSASubsampling(mode="stochastic", max_rows=RF3_N_MSA),
    )
