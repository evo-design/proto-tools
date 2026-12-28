"""All-atom biomolecular structure prediction using OpenDDE-v2."""

import json
import os
import tempfile
from logging import getLogger
from typing import Any, ClassVar, cast

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.entities.structures import BFactorType, MSASubsampling, Structure
from proto_tools.tools.structure_prediction.msa_plan import SentMSA
from proto_tools.tools.structure_prediction.opendde.helpers import (
    build_chain_msa_paths,
    complex_to_opendde_json,
    fold_on_colabfold,
)
from proto_tools.tools.structure_prediction.opendde.opendde import (
    OPENDDE_MSA_DEPTH,
    OpenDDEInput,
    OpenDDEMetrics,
    OpenDDEOutput,
)
from proto_tools.tools.structure_prediction.shared_data_models import (
    Complex,
    ComplexMSAs,
    MSAStructurePredictionConfig,
    align_with_input,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField, ToolInstance
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.progress import progress_bar

logger = getLogger(__name__)

# Bundled model names auto-downloaded by setup.sh; other model_checkpoint values are user paths.
_BUNDLED_MODELS: frozenset[str] = frozenset({"opendde_v2", "opendde_v2_co"})


# ============================================================================
# Data Models
# ============================================================================
# Input:
class OpenDDEV2Input(OpenDDEInput):
    """Input object for OpenDDE-v2 structure prediction, identical to :class:`OpenDDEInput`.

    Attributes:
        complexes (list[Complex]): Complexes to predict structures for; each can mix protein,
            DNA, RNA, and ligand chains. Inherited from ``StructurePredictionInput``.
        msas (list[ComplexMSAs] | None): Pre-computed MSAs, one entry per complex (per-chain MSAs
            keyed by chain index). Populated by ``preprocess()`` or supplied directly. Default: None.
    """


class OpenDDEV2Metrics(OpenDDEMetrics):
    """Per-structure metrics emitted by OpenDDE-v2 prediction, identical to :class:`OpenDDEMetrics`."""


# Output:
class OpenDDEV2Output(OpenDDEOutput):
    """OpenDDE-v2 prediction output.

    Attributes:
        structures (list[Structure]): Predicted structures, one per input complex,
            each carrying an :class:`OpenDDEV2Metrics` instance on ``.metrics``.
    """


# Config:
class OpenDDEV2Config(MSAStructurePredictionConfig):
    """Configuration object for OpenDDE-v2 structure prediction.

    Fields map to the ``opendde pred`` CLI (``--load_checkpoint_path``, ``--sample``, ``--step``,
    ``--cycle``). The structure's B-factors always carry per-atom pLDDT (0-100).

    Inherits from ``MSAStructurePredictionConfig``.

    Attributes:
        model_checkpoint (str): Which OpenDDE-v2 weights to fold with: a bundled model name
            (``"opendde_v2"`` general-purpose or ``"opendde_v2_co"`` design-optimized, both
            downloaded into ``PROTO_MODEL_CACHE`` when the environment is built) or a path to a custom
            OpenDDE-v2 ``.pt`` checkpoint. Default: ``"opendde_v2"``.

        num_samples (int): Independent diffusion samples per complex (``--sample``);
            the best by ranking score is returned. Default: 1.

        num_steps (int): Diffusion denoising steps (``--step``). Higher = more refined but slower.
            Default: 200.

        num_cycles (int): Recycling iterations (``--cycle``). Higher = more accurate but slower.
            Default: 10.

        use_msa (bool): Auto-generate protein MSAs via MMseqs2 homology search; supplied MSAs
            always override this. Inherited. Default: True.

        pair_heterocomplex_msas (bool): Taxonomy-pair heterocomplex protein MSAs. Inherited.
            Default: True.

        msa_search_config (Mmseqs2HomologySearchConfig | None): MMseqs2 search config; only used
            when ``use_msa=True``. Inherited. Default: None.

        include_pae_matrix (bool): Attach the per-token PAE matrix (``pae``) and its mean
            (``avg_pae``) to the metrics; the matrix is O(n_token^2) to serialize. Inherited.
            Default: False.

        device (str): Device to run on (``"cuda"``, ``"cpu"``). Inherited. Default: ``"cuda"``.

        timeout (int | None): Max execution time in seconds; ``None`` waits indefinitely. Default: 1200.
    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, COLABFOLD: {"cuda", "mps"}}

    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="opendde_v2",
        description="Bundled model name ('opendde_v2' or 'opendde_v2_co') or a path to a custom v2 .pt checkpoint.",
    )
    num_samples: int = ConfigField(
        title="Number of Samples",
        default=1,
        ge=1,
        description="Independent diffusion samples per complex (--sample); best by ranking score is kept.",
        reload_on_change=(REFERENCE,),
    )
    num_steps: int = ConfigField(
        title="Number of Diffusion Steps",
        default=200,
        ge=1,
        description="Diffusion denoising steps (--step). Higher = more refined but slower.",
        reload_on_change=(REFERENCE,),
    )
    num_cycles: int = ConfigField(
        title="Number of Recycling Cycles",
        default=10,
        ge=1,
        description="Recycling iterations (--cycle). Higher = more accurate but slower.",
        reload_on_change=(REFERENCE,),
    )
    timeout: int | None = ConfigField(
        title="Timeout",
        default=1200,
        ge=1,
        description="Maximum execution time in seconds.",
        include_in_key=False,
    )

    def incompatible_backend_reason(self, backend: str, device: str) -> str | None:
        """Refuse any checkpoint but ``opendde_v2``, the one ``cf-af3`` ships a port of."""
        if backend == COLABFOLD and self.model_checkpoint != "opendde_v2":
            return (
                f"model_checkpoint={self.model_checkpoint!r} is not implemented for backend 'colabfold', "
                "which runs the 'opendde_v2' weights only"
            )
        return super().incompatible_backend_reason(backend, device)

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local checkpoint file exists only on this machine, so no remote worker can read it."""
        if self.model_checkpoint not in _BUNDLED_MODELS:
            return (
                "model_checkpoint points to a local file. "
                f"Use a bundled model name ({', '.join(sorted(_BUNDLED_MODELS))}), or run locally with "
                "device='gpu' or device='cpu'."
            )
        return None

    @classmethod
    def minimal(cls, **kwargs: Any) -> "OpenDDEV2Config":
        """One sample over 20 diffusion steps and one recycle (defaults: 1, 200, 10).

        The device, seed and placement tests only need the model to load and run, so one
        sample through a short diffusion schedule tests the same thing as the full one.

        Args:
            **kwargs (Any): Field values passed to the config constructor; they take precedence.

        Returns:
            OpenDDEV2Config: Config with cheap-mode sampling applied.
        """
        kwargs.setdefault("num_samples", 1)
        kwargs.setdefault("num_steps", 20)
        kwargs.setdefault("num_cycles", 1)
        return cast("OpenDDEV2Config", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return OpenDDEV2Input(complexes=["MKTL"])  # type: ignore[list-item]


@tool(
    key="opendde-v2-prediction",
    label="OpenDDE-v2 Structure Prediction",
    category="structure_prediction",
    input_class=OpenDDEV2Input,
    config_class=OpenDDEV2Config,
    output_class=OpenDDEV2Output,
    metrics_class=OpenDDEV2Metrics,
    description="All-atom biomolecular structure prediction using OpenDDE-v2",
    uses_gpu=True,
    # OpenDDE resolves "cuda" to cuda:0 of the visible GPUs, so the worker sees only its leased GPU
    pin_visible_devices=True,
    device_count="1",
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=1,
    cacheable=True,
    stochastic=True,
)
def run_opendde_v2_prediction(inputs: OpenDDEV2Input, config: OpenDDEV2Config, instance: Any = None) -> OpenDDEV2Output:
    """Predict all-atom 3D structures using the OpenDDE-v2 co-folding model.

    Runs OpenDDE-v2 via local GPU execution in an isolated environment. Each complex
    is folded independently; the best of ``num_samples`` diffusion samples (by
    ranking score) is returned per complex. MSA generation is delegated to the
    MMseqs2 homology-search tool and supplied to OpenDDE as A3M files.

    Args:
        inputs (OpenDDEV2Input): Validated input with one or more complexes to fold.
        config (OpenDDEV2Config): Validated OpenDDE-v2 configuration (checkpoint,
            sampling parameters, MSA settings, execution options).
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        OpenDDEV2Output: Output with one ``Structure`` per input complex, each
            carrying :class:`OpenDDEV2Metrics` (avg_plddt, ptm, iptm, gpde,
            ranking_score, has_clash) on ``.metrics``.

    See Also:
        - OpenDDE GitHub: https://github.com/aurekaresearch/OpenDDE
        - OpenDDE weights: https://huggingface.co/aurekaresearch/OpenDDE

    Example:
        >>> inputs = OpenDDEV2Input(complexes=[["MVLSPADKTNVKAAW", "GSSGSSGSS"]])
        >>> result = run_opendde_v2_prediction(inputs, OpenDDEV2Config())
        >>> print(f"pLDDT: {result.structures[0].metrics['avg_plddt']:.1f}")
    """
    base_seed = config.seed if config.seed is not None else config.get_random_int()
    # Advance the seed per complex so duplicate inputs get distinct seeds.
    results = [
        _predict_complex(
            config=config,
            sp_complex=comp,
            complex_msas=inputs.msas[dispatch_idx] if inputs.msas else None,
            instance=instance,
            seed=base_seed + dispatch_idx,
            dispatch_idx=dispatch_idx,
        )
        for dispatch_idx, comp in enumerate(
            progress_bar(
                inputs.complexes, desc="Folding structures (OpenDDE-v2)", unit="complex", total=len(inputs.complexes)
            )
        )
    ]
    return OpenDDEV2Output(
        structures=results,
        metadata={
            "num_complexes": len(results),
            "total_chains": sum(s.num_chains for s in results),
        },
    )


def _fold_on_reference(
    config: OpenDDEV2Config,
    sp_complex: Complex,
    complex_msas: ComplexMSAs | None,
    instance: Any,
    seed: int,
    dispatch_idx: int,
) -> tuple[str, dict[str, Any], dict[int, SentMSA]]:
    """Fold one complex with OpenDDE's own package; returns the best sample's mmCIF, its metrics and the rows sent."""
    # Internal label for OpenDDE's ephemeral output files (temp dir is discarded; results returned via Output).
    job_name = f"opendde_v2_{dispatch_idx}"
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "opendde_output")
        os.makedirs(output_dir)

        # Use supplied/auto-generated MSAs when present (unpaired + paired MsaPath); else single-sequence.
        chain_msa_paths, chain_paired_msa_paths, msa_sent = build_chain_msa_paths(
            sp_complex, complex_msas, temp_dir, verbose=config.verbose
        )
        input_json = complex_to_opendde_json(
            sp_complex.chains,
            job_name,
            [seed],
            chain_msa_paths=chain_msa_paths,
            chain_paired_msa_paths=chain_paired_msa_paths,
        )
        input_json_path = os.path.join(temp_dir, f"{job_name}.json")
        with open(input_json_path, "w") as f:
            json.dump([input_json], f, indent=2)

        # OpenDDE featurizes MSAs only with --use_msa, which also makes it search a server for chains without one
        opendde_use_msa = bool(chain_msa_paths or chain_paired_msa_paths)

        input_data = {
            "operation": "predict",
            "input_json_path": input_json_path,
            "output_dir": output_dir,
            "job_name": job_name,
            "model_checkpoint": config.model_checkpoint,
            "num_samples": config.num_samples,
            "num_steps": config.num_steps,
            "num_cycles": config.num_cycles,
            "use_msa": opendde_use_msa,
            "seed": seed,
            # Deterministic GPU algorithms make a seeded call reproducible
            "deterministic": config.seed is not None,
            "device": config.device,
            "verbose": config.verbose,
            "include_pae_matrix": config.include_pae_matrix,
        }
        output_data = ToolInstance.dispatch("opendde_v2", input_data, instance=instance, config=config)

    formatted_metrics = output_data["metrics"]
    metrics_dict: dict[str, Any] = {
        "avg_plddt": float(formatted_metrics["avg_plddt"]),
        "ptm": float(formatted_metrics["ptm"]),
        "iptm": float(formatted_metrics["iptm"]),
        "gpde": float(formatted_metrics["gpde"]),
        "ranking_score": float(formatted_metrics["ranking_score"]),
        "has_clash": bool(formatted_metrics["has_clash"]),
    }
    # PAE is only returned when include_pae_matrix asked for it.
    if "pae" in formatted_metrics:
        metrics_dict["avg_pae"] = float(formatted_metrics["avg_pae"])
        metrics_dict["pae"] = formatted_metrics["pae"]
    return output_data["structure_cif_output"], metrics_dict, msa_sent


def _predict_complex(
    config: OpenDDEV2Config,
    sp_complex: Complex,
    complex_msas: ComplexMSAs | None,
    instance: Any,
    seed: int,
    dispatch_idx: int,
) -> Structure:
    """Fold a single complex with OpenDDE-v2 and return its best-ranked structure.

    Args:
        config (OpenDDEV2Config): OpenDDE-v2 configuration.
        sp_complex (Complex): The complex to fold.
        complex_msas (ComplexMSAs | None): Pre-computed per-chain MSAs for this complex.
        instance (Any): Optional ToolInstance for persistent execution.
        seed (int): Per-complex ``modelSeeds`` value passed to OpenDDE.
        dispatch_idx (int): Position of this complex in the batch (used for the job name).

    Returns:
        Structure: The best-ranked predicted structure with OpenDDE-v2 metrics attached.
    """
    if config.backend == COLABFOLD:
        cif_output, metrics_dict, msa_sent = fold_on_colabfold(
            "opendde_v2", config, sp_complex, complex_msas, seed, instance
        )
    else:
        cif_output, metrics_dict, msa_sent = _fold_on_reference(
            config, sp_complex, complex_msas, instance, seed, dispatch_idx
        )
    structure = Structure(
        structure=cif_output,
        # OpenDDE 2.0 writes per-atom pLDDT (0-100) into the B-factors on every run
        b_factor_type=BFactorType.PLDDT,
        metrics=OpenDDEV2Metrics(**metrics_dict),
        source="opendde-v2-prediction",
    )
    return align_with_input(
        structure,
        sp_complex.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        msa_subsampling=MSASubsampling(mode="stochastic", max_rows=OPENDDE_MSA_DEPTH),
    )
