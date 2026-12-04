"""Nucleo RNA and RNA-complex structure prediction with predicted chemical reactivity."""

import json
import os
import tempfile
from logging import getLogger
from typing import Any, ClassVar, Literal, cast

from proto_tools.entities.structures import BFactorType, Structure
from proto_tools.entities.structures.msa_conditioning import MSASubsampling
from proto_tools.tools.structure_prediction.protenix.protenix import ProtenixInput, _write_msas_to_batch_json
from proto_tools.tools.structure_prediction.shared_data_models import (
    MSAStructurePredictionConfig,
    StructurePredictionOutput,
    align_with_input,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField, ToolInstance
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = getLogger(__name__)

# Checkpoints setup.sh downloads into the weights cache; anything else is a path to a .pt file.
_BUNDLED_CHECKPOINTS: frozenset[str] = frozenset({"nucleo_post_casp"})

# MSA rows Nucleo post-CASP keeps (data.msa.max_size.test in its embedded config), drawn at random.
NUCLEO_MSA_MAX_ROWS = 16384

NucleoRankBy = Literal["plddt", "gpde", "ptm", "ranking_score"]


# ============================================================================
# Data Models
# ============================================================================
# Input:
class NucleoInput(ProtenixInput):
    """Input object for Nucleo structure prediction.

    Nucleo reads the Protenix input JSON, so complexes are converted exactly as for
    Protenix: RNA, DNA and protein chains plus ligands (CCD code or SMILES).

    Attributes:
        complexes (list[Complex]): Complexes to predict, each with one or more RNA, DNA,
            protein or ligand chains. Inherited from ``StructurePredictionInput``.
        msas (list[ComplexMSAs] | None): Pre-computed protein MSAs, one entry per complex,
            keyed by chain index. RNA chains always run query-only (no RNA alignment input
            in this wrapper). Default: None.

    Note:
        Chain modifications are not accepted: the predicted reactivity is reported per
        nucleotide, which needs one token per residue.
    """

    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]] = {"protein", "dna", "rna", "ligand"}
    ALLOWS_CHAIN_MODIFICATIONS = False


class NucleoMetrics(Metrics):
    """Per-structure metrics emitted by Nucleo prediction.

    Metrics documented in ``metric_spec``:
        avg_plddt (float): Mean per-atom pLDDT (0-1); the default ranker. Always present.
        ptm (float): Predicted TM-score (0-1). Always present.
        ptm_rna (float): pTM over RNA tokens with US-align's RNA d0 (0-1). With an RNA chain.
        iptm (float): Interface pTM (0-1). Always present.
        gpde (float): Global predicted distance error. Always present.
        ranking_score (float): 0.8 ipTM + 0.2 pTM - 100 x has_clash. Always present.
        has_clash (bool): Inter-chain clash flag. Always present.
        avg_pae (float): Mean of the per-token PAE matrix in Å. Always present.
        pae (list[list[float]]): Per-token PAE matrix in Å. When include_pae_matrix=True.
        chain_plddt (list[float]): Per-chain pLDDT (0-1). Always present.
        chain_ptm (list[float]): Per-chain pTM (0-1). Always present.
        chain_pair_iptm (list[list[float]]): Pairwise chain ipTM (0-1). Always present.
        reactivity_2a3 (list[list[float]]): Predicted 2A3 reactivity (0-1), one list per RNA chain.
        reactivity_dms (list[list[float]]): Predicted DMS reactivity (0-1), one list per RNA chain.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "avg_plddt": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "ptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "ptm_rna": {
            "availability": "complex has an RNA chain",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "iptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "gpde": {"availability": "always", "type": "float", "min": 0.0, "max": None, "better_values_are": "lower"},
        "ranking_score": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "better_values_are": "higher",
        },
        "has_clash": {"availability": "always", "type": "bool", "min": None, "max": None, "better_values_are": "lower"},
        "avg_pae": {"availability": "always", "type": "float", "min": 0.0, "max": None, "better_values_are": "lower"},
        "pae": {
            "availability": "when include_pae_matrix=True",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": None,
            "better_values_are": "lower",
        },
        "chain_plddt": {
            "availability": "always",
            "type": "list[float]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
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
        "reactivity_2a3": {
            "availability": "complex has an RNA chain",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "context-dependent",
        },
        "reactivity_dms": {
            "availability": "complex has an RNA chain",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "context-dependent",
        },
    }
    primary_metric: str | None = "avg_plddt"


# Output:
class NucleoOutput(StructurePredictionOutput):
    """Nucleo prediction output.

    Attributes:
        structures (list[Structure]): One structure per input complex, the top sample by
            ``rank_by``, each carrying a :class:`NucleoMetrics` instance on ``.metrics``.
            B-factors hold per-atom pLDDT (0-100), and ``Structure.per_residue_plddt`` gives per-residue means on 0-1.
    """


# Config:
class NucleoConfig(MSAStructurePredictionConfig):
    """Configuration object for Nucleo structure prediction.

    Nucleo (Joshi et al. 2026) is an AlphaFold 3 / Protenix-style co-folding model tuned for
    RNA. This wrapper runs upstream ``scripts/predict_with_chemmap.py`` with the Nucleo
    post-CASP settings of ``fleet_specs/nucleo_post_casp_tplfree.yaml`` (no templates, no
    contacts) and returns the top sample per complex.

    Inherits from ``MSAStructurePredictionConfig``.

    Attributes:
        model_checkpoint (str): Bundled checkpoint name (``"nucleo_post_casp"``) or a path to a
            Nucleo post-CASP-architecture ``.pt`` file. Default: ``"nucleo_post_casp"``.
        seeds (list[int]): Diffusion seeds; each produces ``num_diffusion_samples`` structures.
            ``config.seed``, when set, replaces this list. Default ``[101]`` (upstream
            ``predict_rna.py`` default); the paper's protocol uses 15 seeds (101-115).
        num_diffusion_samples (int): Samples per seed. Default 5 (upstream default).
        num_diffusion_steps (int): Denoising steps. Default 200 (upstream default).
        rank_by (NucleoRankBy): Confidence used to pick the returned sample across all seeds.
            Default ``"plddt"`` (upstream default and the ranker the paper evaluated).
        use_msa (bool): Generate protein-chain MSAs with MMseqs2. RNA chains always run
            query-only. Inherited. Default: ``True``.
        msa_search_config (Mmseqs2HomologySearchConfig | None): Optional MMseqs2 search settings.
        pair_heterocomplex_msas (bool): Generate taxonomy-paired MSAs for protein heterocomplexes.
        include_pae_matrix (bool): Attach the full per-token PAE matrix. Default: ``False``.
        timeout (int | None): Maximum execution time in seconds. Default: 3600.
    """

    model_checkpoint: str = ConfigField(
        title="Model Checkpoint",
        default="nucleo_post_casp",
        description="Bundled checkpoint name ('nucleo_post_casp') or a path to a Nucleo .pt checkpoint.",
    )
    seeds: list[int] = ConfigField(
        title="Seeds",
        default=[101],
        min_length=1,
        description="Diffusion seeds; each yields num_diffusion_samples structures. config.seed replaces it.",
    )
    num_diffusion_samples: int = ConfigField(
        title="Number of Diffusion Samples",
        default=5,
        ge=1,
        description="Structures sampled per seed; the top one by rank_by across all seeds is returned.",
    )
    num_diffusion_steps: int = ConfigField(
        title="Number of Diffusion Steps",
        default=200,
        ge=1,
        description="Denoising steps of the diffusion sampler (upstream default 200).",
    )
    rank_by: NucleoRankBy = ConfigField(
        title="Rank By",
        default="plddt",
        description="Confidence that picks the returned sample (upstream ranker; pLDDT is the evaluated one).",
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local checkpoint file exists only on this machine, so no remote worker can read it."""
        if self.model_checkpoint not in _BUNDLED_CHECKPOINTS:
            return (
                "model_checkpoint points to a local file. Use the bundled 'nucleo_post_casp', "
                "or run locally with device='cuda'."
            )
        return None

    @classmethod
    def minimal(cls, **kwargs: Any) -> "NucleoConfig":
        """One diffusion sample (default 5) for the smoke, seed and device tests.

        Args:
            **kwargs (Any): Field values passed to the config constructor; they take precedence.

        Returns:
            NucleoConfig: Config with one diffusion sample and MSA search off.
        """
        kwargs.setdefault("num_diffusion_samples", 1)
        return cast("NucleoConfig", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Pre-miR-20a (PDB 9OBM, 73 nt), the upstream quickstart target."""
    return NucleoInput(complexes=["GGUAGCACUAAAGUGCUUAUAGUGCAGGUAGUGUUUAGUUAUCUACUGCAUUAUGAGCACUUAAAGUACUGCC"])  # type: ignore[list-item]


@tool(
    key="nucleo-prediction",
    label="Nucleo RNA Structure Prediction",
    category="structure_prediction",
    input_class=NucleoInput,
    config_class=NucleoConfig,
    output_class=NucleoOutput,
    metrics_class=NucleoMetrics,
    description="RNA and RNA-complex 3D structure, confidence and predicted 2A3/DMS reactivity with Nucleo",
    uses_gpu=True,
    device_count="1",
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=None,
    cacheable=True,
    stochastic=True,
)
def run_nucleo_prediction(
    inputs: NucleoInput,
    config: NucleoConfig,
    instance: Any = None,
) -> NucleoOutput:
    """Predict 3D structures, confidences and chemical reactivity with Nucleo.

    All complexes go to one upstream ``predict_with_chemmap.py`` call, which reseeds before
    each target, so a complex gets the same structures whether it is run alone or batched.

    Args:
        inputs (NucleoInput): Complexes to predict, with optional protein MSAs.
        config (NucleoConfig): Checkpoint, seeds, sampling and ranking settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        NucleoOutput: One ``Structure`` per complex (top sample by ``rank_by``) carrying
            :class:`NucleoMetrics`, including per-RNA-chain predicted 2A3 and DMS reactivity.

    Example:
        >>> result = run_nucleo_prediction(NucleoInput(complexes=["GGGAAACUCC"]), NucleoConfig())
        >>> print(result.structures[0].metrics["avg_plddt"], result.structures[0].metrics["ptm_rna"])
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "nucleo_output")
        os.makedirs(output_dir)

        job_names = [f"nucleo_job_{i}" for i in range(len(inputs.complexes))]
        batch_json: list[dict[str, Any]] = []
        for i, name in enumerate(job_names):
            batch_json.extend(inputs.to_json(i, name=name))
        # Nucleo reads protein MSAs exactly as Protenix does (unpairedMsaPath / pairedMsaPath).
        msa_sent_by_job = _write_msas_to_batch_json(batch_json, inputs, cast(Any, config), temp_dir)
        _warn_on_protein_chains_without_msa(inputs, msa_sent_by_job)

        input_json_path = os.path.join(temp_dir, "nucleo_input.json")
        with open(input_json_path, "w") as f:
            json.dump(batch_json, f)

        seeds = [config.seed] if config.seed is not None else list(config.seeds)
        rna_chain_positions = [
            [idx for idx, chain in enumerate(comp.chains) if chain.entity_type == "rna"] for comp in inputs.complexes
        ]
        logger.info(f"Running Nucleo prediction for {len(inputs.complexes)} complex(es)...")
        output_data = ToolInstance.dispatch(
            "nucleo",
            {
                "operation": "predict",
                "input_json_path": input_json_path,
                "output_dir": output_dir,
                "job_names": job_names,
                "rna_chain_positions": rna_chain_positions,
                "model_checkpoint": config.model_checkpoint,
                "seeds": seeds,
                "num_diffusion_samples": config.num_diffusion_samples,
                "num_diffusion_steps": config.num_diffusion_steps,
                "rank_by": config.rank_by,
                "include_pae_matrix": config.include_pae_matrix,
                "device": config.device,
                "verbose": config.verbose,
            },
            instance=instance,
            config=config,
        )

    structures = []
    for idx, (comp, job_result) in enumerate(zip(inputs.complexes, output_data["results"], strict=True)):
        structure = Structure(
            structure=job_result["structure_cif_output"],
            b_factor_type=BFactorType.PLDDT,
            metrics=NucleoMetrics(**job_result["metrics"]),
            source="nucleo-prediction",
        )
        structures.append(
            align_with_input(
                structure,
                comp.chains,
                complex_msas=inputs.msas[idx] if inputs.msas else None,
                report_msa=True,
                msa_sent=msa_sent_by_job[idx],
                msa_subsampling=MSASubsampling(mode="stochastic", max_rows=NUCLEO_MSA_MAX_ROWS),
            )
        )
        logger.debug(f"nucleo: complex {idx} -> seed {job_result['seed']} sample {job_result['sample_index']}")

    return NucleoOutput(structures=structures)


# ============================================================================
# Helper Functions
# ============================================================================
def _warn_on_protein_chains_without_msa(inputs: NucleoInput, msa_sent_by_job: list[dict[int, Any]]) -> None:
    """Warn once per complex whose protein chains fold without an MSA (upstream would refuse them)."""
    for idx, comp in enumerate(inputs.complexes):
        missing = [
            str(i)
            for i, chain in enumerate(comp.chains)
            if chain.entity_type == "protein" and i not in msa_sent_by_job[idx]
        ]
        if missing:
            logger.warning(
                "nucleo: complex %d protein chain(s) %s have no MSA and fold from sequence alone "
                "(upstream --allow_missing_protein_msa True); this can lower protein-RNA accuracy a lot.",
                idx,
                ", ".join(missing),
            )
