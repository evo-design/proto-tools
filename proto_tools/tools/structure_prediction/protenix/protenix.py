"""proto_tools/tools/structure_prediction/protenix/protenix.py.

Protein structure prediction using Protenix.

Example:
    >>> from proto_tools.tools.structure_prediction.protenix import run_protenix, ProtenixConfig
    >>> config = ProtenixConfig()
    >>> result = run_protenix(ProtenixInput(complexes=["MVLSPADKTNVKAAW"]), config)
    >>> print(f"Confidence: {result.structures[0].metrics['confidence_score']:.2f}")
"""

import json
import os
import tempfile
from dataclasses import dataclass
from logging import getLogger
from typing import Any, ClassVar, Literal, cast, get_args

import numpy as np
from pydantic import model_validator

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.entities.ligands import Fragment
from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import BFactorType, Structure
from proto_tools.entities.structures.msa_conditioning import MSASubsampling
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
    Complex,
    ComplexMSAs,
    MSAStructurePredictionConfig,
    StructurePredictionInput,
    StructurePredictionOutput,
    align_with_input,
    count_structure_tokens,
    resolve_chain_ids,
    write_paired_a3m_with_uniprot_headers,
    write_query_only_a3m,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField, PerBackend, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = getLogger(__name__)

# MSA rows Protenix keeps (data_configs["msa"]["max_size"]); it draws a random row count from them per pass.
PROTENIX_MSA_MAX_ROWS = 16384

ProtenixModelName = Literal[
    "protenix_base_default_v1.0.0",
    "protenix_base_20250630_v1.0.0",
    "protenix_base_default_v0.5.0",
    "protenix_base_constraint_v0.5.0",
    "protenix_mini_esm_v0.5.0",
    "protenix_mini_ism_v0.5.0",
    "protenix_mini_default_v0.5.0",
    "protenix_tiny_default_v0.5.0",
    "protenix-v2",
]

# Only protenix-v2 hard-rejects oversized inputs upstream (runner/inference.py:
# n_token > 2560 raises); other models adjust precision for large inputs instead.
_PROTENIX_V2_MODEL = "protenix-v2"
_PROTENIX_V2_MAX_TOKENS = 2560


# ============================================================================
# Data Models
# ============================================================================
# Input:
class ProtenixInput(StructurePredictionInput):
    """Input object for Protenix structure prediction.

    Provide proteins, DNA, RNA, and ligands for 3D structure prediction with Protenix,
    an open-source reimplementation of AlphaFold3.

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
        Protenix supports entity types: ``"protein"``, ``"dna"``, ``"rna"``, and ``"ligand"``.
        Entity types are automatically inferred if not explicitly provided. Invalid
        entity types will raise a validation error.

        Protenix supports chain modifications (PTMs, nucleotide modifications) using
        CCD codes, similar to AlphaFold3.
    """

    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]] = {"protein", "dna", "rna", "ligand"}
    ALLOWS_CHAIN_MODIFICATIONS = True

    def to_json(self, complex_idx: int, name: str) -> list[dict[str, Any]]:
        """Convert a complex to Protenix JSON input format.

        Args:
            complex_idx (int): Index of the complex to convert
            name (str): Name identifier for the prediction job

        Returns:
            list[dict[str, Any]]: List containing a single dict in Protenix JSON format
        """
        comp = self.complexes[complex_idx]
        sequences = []

        # Build one Protenix sequence entry per chain
        for chain in comp.chains:
            entry: dict[str, Any]
            if isinstance(chain, Fragment):
                # Prefer CCD code: Protenix uses internal CCD parameterization,
                # avoiding RDKit↔Protenix SMILES canonicalization mismatches.
                ligand_str = f"CCD_{chain.ccd_code}" if chain.ccd_code else chain.smiles
                entry = {"ligand": {"ligand": ligand_str, "count": 1}}
                sequences.append(entry)
                continue

            e_type = chain.entity_type
            seq = chain.sequence

            # Map protein PTMs to CCD-coded ptmType entries
            if e_type == "protein":
                entry = {"proteinChain": {"sequence": seq, "count": 1}}
                if chain.modifications:
                    entry["proteinChain"]["modifications"] = [
                        {
                            "ptmType": f"CCD_{mod.modification_code}",
                            "ptmPosition": mod.position,
                        }
                        for mod in chain.modifications
                    ]

            # Map DNA and RNA modifications the same way, with nucleotide field names
            elif e_type == "dna":
                entry = {"dnaSequence": {"sequence": seq, "count": 1}}
                if chain.modifications:
                    entry["dnaSequence"]["modifications"] = [
                        {
                            "modificationType": f"CCD_{mod.modification_code}",
                            "basePosition": mod.position,
                        }
                        for mod in chain.modifications
                    ]

            elif e_type == "rna":
                entry = {"rnaSequence": {"sequence": seq, "count": 1}}
                if chain.modifications:
                    entry["rnaSequence"]["modifications"] = [
                        {
                            "modificationType": f"CCD_{mod.modification_code}",
                            "basePosition": mod.position,
                        }
                        for mod in chain.modifications
                    ]

            sequences.append(entry)

        return [{"name": name, "sequences": sequences}]


class ProtenixMetrics(Metrics):
    """Per-structure metrics emitted by Protenix prediction.

    Metrics documented in ``metric_spec``:
        confidence_score (float): Protenix ranking score. Always present.
        ptm (float): Predicted TM-score (0-1). Always present.
        iptm (float): Interface predicted TM-score (0-1). Always present.
        avg_plddt (float): Average predicted LDDT score (0-1). Always present.
        gpde (float): Global predicted distance error. Always present.
        avg_pae (float): Mean of the per-token PAE matrix in Å. Always present.
        pae (list[list[float]]): Full per-token PAE matrix in Å. Present when include_pae_matrix=True.
        chain_ptm (list[float]): Per-chain pTM scores. Depends on model output.
        chain_plddt (list[float]): Per-chain pLDDT scores. Depends on model output.
        chain_pair_iptm (list[list[float]]): Pairwise chain ipTM. Depends on model output.
        has_clash (bool): Whether clashes were detected. Depends on model output.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "confidence_score": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "better_values_are": "higher",
        },
        "ptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "iptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "avg_plddt": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "gpde": {"availability": "always", "type": "float", "min": 0.0, "max": None, "better_values_are": "lower"},
        "avg_pae": {"availability": "always", "type": "float", "min": 0.0, "max": None, "better_values_are": "lower"},
        "pae": {
            "availability": "when include_pae_matrix=True",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": None,
            "better_values_are": "lower",
        },
        "chain_ptm": {
            "availability": "depends on model output",
            "type": "list[float]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "chain_plddt": {
            "availability": "depends on model output",
            "type": "list[float]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "chain_pair_iptm": {
            "availability": "depends on model output",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
        "has_clash": {
            "availability": "depends on model output",
            "type": "bool",
            "min": None,
            "max": None,
            "better_values_are": "lower",
        },
    }
    primary_metric: str | None = "confidence_score"


# Output:
class ProtenixOutput(StructurePredictionOutput):
    """Protenix prediction output.

    Attributes:
        structures (list[Structure]): Predicted structures, each carrying a
            :class:`ProtenixMetrics` instance on ``.metrics``.
    """


# Config:
class ProtenixConfig(MSAStructurePredictionConfig):
    """Configuration object for Protenix structure prediction.

    Configure Protenix, ByteDance Research's open-source reimplementation of
    AlphaFold3 for proteins, DNA, RNA, and ligands.

    Inherits from ``MSAStructurePredictionConfig``.

    Attributes:
        model_name (ProtenixModelName): Protenix model variant to use. Available models:

            **Base models** (full-parameter, highest accuracy, 10 recycle iterations,
            200 diffusion steps):

            - ``"protenix_base_default_v1.0.0"``: Recommended default. Best overall
              accuracy with inference-time scaling.
            - ``"protenix_base_20250630_v1.0.0"``: Same architecture as v1.0.0 but
              with a more recent training data cutoff (June 2025).
            - ``"protenix_base_default_v0.5.0"``: Earlier base model version.
            - ``"protenix_base_constraint_v0.5.0"``: Supports contact and pocket
              constraints via additional embedders for incorporating experimental
              structural priors.

            **Mini models** (lightweight, fewer parameters, 4 recycle iterations,
            5 diffusion steps):

            - ``"protenix_mini_default_v0.5.0"``: Compact model for faster predictions.
            - ``"protenix_mini_esm_v0.5.0"``: Uses ESM2 protein language model
              embeddings. Good when MSAs are unavailable.
            - ``"protenix_mini_ism_v0.5.0"``: Uses ISM (inverse structure model)
              embeddings. Alternative to ESM for MSA-free prediction.

            **Tiny model** (ultra-lightweight, fewest parameters, 4 recycle iterations,
            5 diffusion steps):

            - ``"protenix_tiny_default_v0.5.0"``: Smallest and fastest variant for
              high-throughput screening or resource-constrained environments.

            **Scaled-up model** (enhanced capacity, ~464M params, 10 recycle iterations,
            200 diffusion steps; **weights are gated by ByteDance, not auto-downloaded**):

            - ``"protenix-v2"``: Wider representation (``c_z=256``) with scaled-up
              modules. v2 weights are not currently distributed publicly; if you have
              a copy, place it under the configured weights directory. Inputs are
              capped at 2,560 tokens for this model (a hard upstream limit); the other
              models have no token cap.

            Default: ``"protenix_base_default_v1.0.0"`` on the reference backend, and
            ``"protenix-v2"`` on ``colabfold``, the one model that backend runs.

        seeds (list[int]): How many seeds Protenix runs when the common
            ``BaseConfig.seed`` field is unset; the listed values themselves are
            ignored and a fresh random seed is drawn per entry. Each seed produces
            ``num_diffusion_samples`` independent structure samples. A single seed
            is sufficient for most use cases; more seeds may help for challenging
            docking tasks such as antibody-antigen complexes. Default: ``[0]``.

        num_diffusion_samples (int): Independent structure samples per seed; only the
            best by ranking score is returned. Higher = more thorough but slower.
            Default 5 (matches upstream).

        num_diffusion_steps (int | None): Denoising steps in the diffusion process.
            ``None`` uses the upstream schedule: 200 for base/constraint, 5 for mini/tiny.
            Default ``None``.

        num_pairformer_cycles (int | None): Pairformer refinement passes through the model.
            ``None`` uses the upstream schedule: 10 for base/constraint, 4 for mini/tiny.
            Default ``None``.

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

        device: Device to run the model on (e.g., ``"cuda"``, ``"cpu"``). Inherited
            from ``StructurePredictionConfig``. Default: ``"cuda"``.

        include_pae_matrix (bool): Attach ``pae`` (``avg_pae`` always emitted). Default: ``False``.

        verbose: Whether to print status messages during execution including
            MSA generation, model loading, and prediction progress. Inherited from
            ``StructurePredictionConfig``. Default: ``False``.

        timeout (int | None): Maximum execution time in seconds. Base models need
            ~10-15 minutes on slower GPUs. ``None`` waits indefinitely. Default: 1200.

    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, COLABFOLD: {"cuda", "mps"}}

    model_name: ProtenixModelName = ConfigField(
        title="Model Name",
        default=PerBackend({REFERENCE: "protenix_base_default_v1.0.0", COLABFOLD: _PROTENIX_V2_MODEL}),
        description="Protenix model variant to use for structure prediction",
        reload_on_change=True,
        backend_incompatible_values={
            COLABFOLD: tuple(name for name in get_args(ProtenixModelName) if name != _PROTENIX_V2_MODEL)
        },
    )

    seeds: list[int] = ConfigField(
        title="Seeds",
        default=[0],
        description="Number of random seeds Protenix runs when the common seed field is unset.",
    )

    num_diffusion_samples: int = ConfigField(
        title="Number of Diffusion Samples",
        default=5,
        ge=1,
        description="Structure samples per seed; best by ranking score is kept. Higher = more thorough but slower.",
    )

    num_diffusion_steps: int | None = ConfigField(
        title="Number of Diffusion Steps",
        default=None,
        ge=1,
        description="Denoising steps. Default depends on model_name (base/constraint=200, mini/tiny=5).",
    )

    num_pairformer_cycles: int | None = ConfigField(
        title="Number of Pairformer Cycles",
        default=None,
        ge=0,
        description="Pairformer refinement passes. Default depends on model_name (base/constraint=10, mini/tiny=4).",
    )

    timeout: int | None = ConfigField(
        title="Timeout",
        default=1200,
        ge=1,
        description="Maximum execution time in seconds (base models typically need 10-15 min on slower GPUs).",
        include_in_key=False,
    )

    def _v2_token_limit_reason(self, inputs: ProtenixInput) -> str | None:
        """Return why ``inputs`` exceeds ``protenix-v2``'s 2,560-token cap, or None."""
        for comp_idx, comp in enumerate(inputs.complexes):
            n_tokens = count_structure_tokens(comp.chains)
            if n_tokens > _PROTENIX_V2_MAX_TOKENS:
                return (
                    f"complex {comp_idx} has {n_tokens} tokens, exceeding the "
                    f"{_PROTENIX_V2_MODEL} model's {_PROTENIX_V2_MAX_TOKENS}-token limit"
                )
        return None

    def invalid_input_reason(self, inputs: ProtenixInput) -> str | None:  # type: ignore[override]
        """Refuse a complex over protenix-v2's hard token cap when that model was explicitly requested."""
        if (
            "model_name" in self.model_fields_set
            and self.model_name == _PROTENIX_V2_MODEL
            and (reason := self._v2_token_limit_reason(inputs)) is not None
        ):
            return reason
        return super().invalid_input_reason(inputs)

    def incompatible_input_reason(  # type: ignore[override]
        self, inputs: ProtenixInput, backend: str, device: str
    ) -> str | None:
        """Refuse a complex over protenix-v2's cap when ``backend``'s default selected ``protenix-v2``.

        An explicit ``model_name="protenix-v2"`` fails universally in :meth:`invalid_input_reason`;
        when ``model_name`` was left unset, only backends whose ``PerBackend`` default is
        ``protenix-v2`` (such as ``colabfold``) are subject to the cap, so another backend whose
        default model is uncapped can still run the call. ``backend``'s own default is read here,
        so a direct call answers for ``backend`` rather than for whichever one this config holds.
        """
        if (
            "model_name" not in self.model_fields_set
            and self.with_backend_defaults(backend).model_name == _PROTENIX_V2_MODEL
            and (reason := self._v2_token_limit_reason(inputs)) is not None
        ):
            return f"backend {backend!r} defaults model_name to {_PROTENIX_V2_MODEL!r}, and {reason}"
        return super().incompatible_input_reason(inputs, backend, device)

    @model_validator(mode="after")
    def resolve_schedule_defaults(self) -> "ProtenixConfig":
        """Fill cycles/steps from model_name when unset; preserve explicit values."""
        is_lightweight = "mini" in self.model_name or "tiny" in self.model_name
        cycles, steps = (4, 5) if is_lightweight else (10, 200)
        if self.num_pairformer_cycles is None:
            self.num_pairformer_cycles = cycles
        if self.num_diffusion_steps is None:
            self.num_diffusion_steps = steps
        return self

    @classmethod
    def minimal(cls, **kwargs: Any) -> "ProtenixConfig":
        """The backend's own default model on a short schedule with one diffusion sample (defaults: 10, 200, 5).

        The model is left to each backend's default, so the same minimal config runs on every
        backend; colabfold runs only ``protenix-v2``. Both defaults read MSAs.
        """
        kwargs.setdefault("num_pairformer_cycles", 4)
        kwargs.setdefault("num_diffusion_steps", 5)
        kwargs.setdefault("num_diffusion_samples", 1)
        return cast("ProtenixConfig", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return ProtenixInput(complexes=["MKTL"])  # type: ignore[list-item]


@tool(
    key="protenix-prediction",
    label="Protenix Structure Prediction",
    category="structure_prediction",
    input_class=ProtenixInput,
    config_class=ProtenixConfig,
    output_class=ProtenixOutput,
    metrics_class=ProtenixMetrics,
    description="Multi-modal structure prediction using Protenix (open-source AlphaFold3)",
    uses_gpu=True,
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=1,
    cacheable=True,
    stochastic=True,
)
def run_protenix(
    inputs: ProtenixInput,
    config: ProtenixConfig,
    instance: Any = None,
) -> ProtenixOutput:
    """Predict 3D structures using Protenix.

    Uses Protenix, an open-source reimplementation of AlphaFold3 by ByteDance
    Research, to predict 3D structures of proteins, DNA, RNA, ligands, and their
    complexes. Supports local GPU execution via isolated Python environments.

    All input complexes are batched into a single Protenix CLI call for efficiency,
    avoiding repeated model loading.

    Args:
        inputs (ProtenixInput): Validated input containing one or more complexes to
            predict structures for.
        config (ProtenixConfig): Validated Protenix configuration specifying model
            variant, MSA settings, diffusion parameters, and execution options.

        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        ProtenixOutput: Structured output containing:
            - ``structures``: List of ``Structure`` instances, one per input complex
            - Each structure includes coordinates and confidence metrics:

                confidence_score: Ranking score used to select the best sample.
                    Weighted combination of confidence metrics. Range: 0.0-1.0.

                ptm: Predicted Template Modeling score measuring overall structural
                    accuracy. Range: 0.0-1.0.

                iptm: Interface PTM score measuring confidence in inter-chain
                    interfaces. Range: 0.0-1.0.

                avg_plddt: Average per-residue confidence (pLDDT), normalized to
                    0.0-1.0. Higher values indicate more confident predictions.

                gpde: Global Predicted Distance Error in Angstroms. Lower values
                    indicate more confident relative positioning.

                chain_ptm: Per-chain PTM scores.

                chain_plddt: Per-chain pLDDT scores.

                chain_pair_iptm: Pairwise interface PTM scores
                    between all chain pairs.

                has_clash: Whether the predicted structure has steric clashes.

    See Also:
        - Protenix GitHub: https://github.com/bytedance/Protenix
        - Protenix paper: https://www.biorxiv.org/content/10.1101/2025.01.08.631967

    Example:
        >>> inputs = ProtenixInput(complexes=[["MVLSPADKTNVKAAW", "GSSGSSGSS"]])
        >>> config = ProtenixConfig(
        ...     model_name="protenix_base_default_v1.0.0",
        ...     num_diffusion_samples=5,
        ...     verbose=True,
        ... )
        >>> result = run_protenix(inputs, config)
        >>> print(f"Confidence: {result.structures[0].metrics['confidence_score']:.2f}")
    """
    if config.backend == COLABFOLD:
        seeds_by_complex = protenix_seeds(config, len(inputs.complexes))
        structures = [
            _run_on_colabfold(config, inputs, index, seeds, instance) for index, seeds in enumerate(seeds_by_complex)
        ]
        return ProtenixOutput(structures=structures)
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = os.path.join(temp_dir, "protenix_output")
        os.makedirs(output_dir)

        # Build batched input JSON for all complexes
        batch_json = []
        for i in range(len(inputs.complexes)):
            batch_json.extend(inputs.to_json(i, name=f"protenix_job_{i}"))

        # Write pre-computed MSAs and inject paths into the batch JSON (one job per complex)
        msa_sent_by_job = _write_msas_to_batch_json(batch_json, inputs, config, temp_dir)

        logger.info(f"Running Protenix prediction for {len(inputs.complexes)} complex(es)...")
        # Protenix takes one seed list per run, so each complex is its own run on the held model.
        job_results = []
        for index, (job, seeds) in enumerate(
            zip(batch_json, protenix_seeds(config, len(inputs.complexes)), strict=True)
        ):
            input_json_path = os.path.join(temp_dir, f"protenix_input_{index}.json")
            with open(input_json_path, "w") as f:
                json.dump([job], f)
            (job_result,) = ToolInstance.dispatch(
                "protenix",
                {
                    "operation": "predict",
                    "input_json_path": input_json_path,
                    "output_dir": output_dir,
                    "model_name": config.model_name,
                    "seeds": ",".join(str(seed) for seed in seeds),
                    "num_diffusion_samples": config.num_diffusion_samples,
                    "num_diffusion_steps": config.num_diffusion_steps,
                    "num_pairformer_cycles": config.num_pairformer_cycles,
                    "use_msa": config.use_msa,
                    "include_pae_matrix": config.include_pae_matrix,
                    "chain_ids": {job["name"]: resolve_chain_ids(inputs.complexes[index].chains)},
                    "device": config.device,
                    "verbose": config.verbose,
                },
                instance=instance,
                config=config,
            )["results"]
            job_results.append(job_result)

    # Parse results for each complex
    results = []
    for dispatch_idx, (comp, job_result) in enumerate(zip(inputs.complexes, job_results, strict=True)):
        raw_metrics = job_result.get("metrics", {})

        def _maybe_float(key: str, scale: float = 1.0, raw: dict[str, Any] = raw_metrics) -> float | None:
            """Return ``float(raw[key]) * scale`` if the key is present, else ``None``.

            ``None`` is stripped by ``Metrics._exclude_none_values`` so absent metrics
            are truly absent in the output (vs. a silent ``0.0`` fallback that would
            be indistinguishable from a legitimate 0.0 value).
            """
            return float(raw[key]) * scale if key in raw else None

        metrics = ProtenixMetrics(
            confidence_score=_maybe_float("ranking_score"),
            ptm=_maybe_float("ptm"),
            iptm=_maybe_float("iptm"),
            avg_plddt=_maybe_float("plddt", scale=1 / 100.0),
            gpde=_maybe_float("gpde"),
            avg_pae=_maybe_float("avg_pae"),
            pae=raw_metrics.get("pae"),
            chain_ptm=raw_metrics.get("chain_ptm"),
            chain_plddt=raw_metrics.get("chain_plddt"),
            chain_pair_iptm=raw_metrics.get("chain_pair_iptm"),
            has_clash=raw_metrics.get("has_clash"),
        )

        structure = Structure(
            structure=job_result["structure_cif_output"],
            b_factor_type=BFactorType.PLDDT,
            metrics=metrics,
            source="protenix-prediction",
        )
        msa_sent = msa_sent_by_job[dispatch_idx]
        results.append(
            align_with_input(
                structure,
                comp.chains,
                complex_msas=inputs.msas[dispatch_idx] if inputs.msas else None,
                report_msa=True,
                msa_sent=msa_sent,
                msa_subsampling=MSASubsampling(mode="stochastic", max_rows=PROTENIX_MSA_MAX_ROWS),
            )
        )

    return ProtenixOutput(structures=results)


# ============================================================================
# Helper Functions
# ============================================================================
def _write_msas_to_batch_json(
    batch_json: list[dict[str, Any]],
    inputs: ProtenixInput,
    config: ProtenixConfig,
    temp_dir: str,
) -> list[dict[int, SentMSA]]:
    """Write per-complex MSAs to A3M files, inject paths into batch JSON, and return what was sent.

    For complexes with multiple protein chains the per-chain MSAs are also
    written as the ``pairedMsaPath`` (rows are taxonomy-aligned by position
    when sourced from a paired query).

    Args:
        batch_json (list[dict[str, Any]]): List of Protenix job dicts (modified in place).
        inputs (ProtenixInput): ProtenixInput with the original complexes and pre-computed MSAs.
        config (ProtenixConfig): ProtenixConfig with verbose setting.
        temp_dir (str): Directory for writing A3M files.

    Returns:
        list[dict[int, SentMSA]]: Per job, the rows written per protein chain index.
    """
    sent_by_job: list[dict[int, SentMSA]] = [{} for _ in batch_json]
    if inputs.msas is None:
        return sent_by_job

    msa_dir = os.path.join(temp_dir, "msas")
    os.makedirs(msa_dir, exist_ok=True)

    for job_idx, job in enumerate(batch_json):
        chain_msas = protenix_chain_msas(inputs.complexes[job_idx], inputs.msas[job_idx])
        proteins = (entry["proteinChain"] for entry in job["sequences"] if "proteinChain" in entry)
        for chain, entry in zip(chain_msas, proteins, strict=True):
            a3m_path = os.path.join(msa_dir, f"job_{job_idx}_chain_{chain.index}.a3m")
            if chain.unpaired is None:
                write_query_only_a3m(chain.sequence, a3m_path)
            else:
                chain.unpaired.to_a3m_file(a3m_path, query_index=0)
            entry["unpairedMsaPath"] = a3m_path
            if chain.paired is not None:
                entry["pairedMsaPath"] = os.path.join(msa_dir, f"job_{job_idx}_chain_{chain.index}.paired.a3m")
                write_paired_a3m_with_uniprot_headers(chain.paired, entry["pairedMsaPath"])
            sent_by_job[job_idx][chain.index] = chain.sent
            if config.verbose:
                logger.info(f"Assigned MSA to chain {chain.index} in complex {job_idx}: {chain.sent}")
    return sent_by_job


@dataclass(frozen=True)
class ProtenixChainMSA:
    """The alignment rows Protenix is given for one protein chain. Both backends send these.

    Attributes:
        index (int): The chain's index in the complex.
        sequence (str): The chain's sequence.
        unpaired (MSA | None): Its unpaired rows, or None for its query alone.
        paired (MSA | None): Its rows aligned by row across chains, or None when it has none.
        sent (SentMSA): The rows sent, for the MSA report.
    """

    index: int
    sequence: str
    unpaired: MSA | None
    paired: MSA | None
    sent: SentMSA


def protenix_chain_msas(comp: Complex, complex_msas: ComplexMSAs) -> list[ProtenixChainMSA]:
    """Return the rows of every protein chain, in chain order, for Protenix's unpaired and paired MSA slots.

    The unpaired slot gets the chain's deep unpaired MSA when the bundle has one, else its primary
    MSA, else its query alone: Protenix searches its own MSA server for a complex with a protein
    chain left without one. A paired bundle also fills the paired slot, which Protenix merges into
    the unpaired rows (``msa_pair_as_unpair``) and pairs across chains only for two or more distinct
    protein sequences. Chains of four or fewer residues read no MSA.

    Args:
        comp (Complex): The complex being predicted.
        complex_msas (ComplexMSAs): The complex's MSA bundle.

    Returns:
        list[ProtenixChainMSA]: One entry per protein chain.
    """
    chains = protein_chain_msas(comp.chains, complex_msas)
    is_paired = complex_msas.paired
    pairs = af3_style_pairing(
        (chain.chain.sequence for chain in chains), sum(chain.primary is not None for chain in chains), is_paired
    )
    result: list[ProtenixChainMSA] = []
    for chain in chains:
        short = short_chain_reason(chain.chain, "Protenix")
        unpaired = chain.unpaired or chain.primary
        if chain.primary is None:
            sent = SentMSA(rows=len(unpaired) if unpaired is not None else 1, ignored_reason=short)
        else:
            sent = SentMSA(
                rows=len(chain.primary) if is_paired else len(chain.unpaired or chain.primary),
                # Without a deep unpaired MSA the unpaired rows repeat the paired ones: no extra depth.
                unpaired_rows=len(chain.unpaired) - 1 if is_paired and chain.unpaired is not None else 0,
                paired=pairs,
                ignored_reason=short,
            )
        paired = chain.primary if is_paired else None
        result.append(ProtenixChainMSA(chain.index, chain.chain.sequence, unpaired, paired, sent))
    return result


def colabfold_protenix_job(
    comp: Complex, complex_msas: ComplexMSAs | None, name: str, seeds: list[int]
) -> tuple[AF3JobJSON, dict[int, SentMSA]]:
    """Build the ``cf-af3`` job for a complex, with the rows the reference is written inline.

    Args:
        comp (Complex): The complex to fold.
        complex_msas (ComplexMSAs | None): The complex's MSA bundle, if any.
        name (str): The job's name.
        seeds (list[int]): ``modelSeeds``.

    Returns:
        tuple[AF3JobJSON, dict[int, SentMSA]]: The job, and the rows sent per protein chain index.
    """
    chains = protenix_chain_msas(comp, complex_msas) if complex_msas is not None else []
    msas = {
        chain.index: InlineMSA(
            unpaired=[chain.sequence] if chain.unpaired is None else chain.unpaired.to_a3m_string().split("\n")[1::2],
            paired=None if chain.paired is None else list(chain.paired.aligned_sequences),
        )
        for chain in chains
    }
    return colabfold_job(comp, name, seeds, msas), {chain.index: chain.sent for chain in chains}


def protenix_seeds(config: ProtenixConfig, n_complexes: int) -> list[list[int]]:
    """Return each complex's seeds, the same on both backends.

    Seeded, a run takes ``seed`` alone; unseeded, it draws one fresh seed per entry of ``seeds``.
    Each complex shifts them by its index times their count, so duplicate inputs never share a seed.

    Args:
        config (ProtenixConfig): Protenix config.
        n_complexes (int): Number of complexes in the call.

    Returns:
        list[list[int]]: Per complex, its seeds.
    """
    base = [config.seed] if config.seed is not None else [config.get_random_int() for _ in config.seeds or [0]]
    return [[seed + index * len(base) for seed in base] for index in range(n_complexes)]


def _run_on_colabfold(
    config: ProtenixConfig, inputs: ProtenixInput, index: int, seeds: list[int], instance: Any
) -> Structure:
    """Fold one complex with ``cf-af3 --model=protenix2`` and report Protenix's metrics.

    The worker turns the settings sent here into ``cf-af3`` flags.
    """
    comp = inputs.complexes[index]
    complex_msas = inputs.msas[index] if inputs.msas else None
    job, sent = colabfold_protenix_job(comp, complex_msas, f"protenix_job_{index}", seeds)
    result = ToolInstance.dispatch(
        "protenix",
        {
            "job": job,
            "device": config.device,
            "seeds": seeds,
            "num_diffusion_samples": config.num_diffusion_samples,
            "num_diffusion_steps": config.num_diffusion_steps,
            "num_pairformer_cycles": config.num_pairformer_cycles,
        },
        instance=instance,
        config=config,
    )
    # The best sample by ranking score, as the reference keeps; cf-af3 scores Protenix-2 with the same formula.
    sample = max(result["samples"], key=lambda sample: sample["summary"]["ranking_score"])
    fold = colabfold_metrics(sample["confidences"], sample["summary"])
    pair_iptm = np.asarray(fold["pair_chains_iptm"], dtype=np.float64)
    np.fill_diagonal(pair_iptm, 0.0)
    metrics = ProtenixMetrics(
        confidence_score=fold["ranking_score"],
        ptm=fold["ptm"],
        iptm=fold["iptm"] or 0.0,  # Protenix reports 0 for a single chain
        avg_plddt=fold["plddt"] / 100.0,
        gpde=fold["gpde"],
        avg_pae=fold["avg_pae"],
        pae=fold["pae"] if config.include_pae_matrix else None,
        chain_ptm=fold["chains_ptm"],
        # Protenix reports each chain's pLDDT on 0 to 1 and no chain's ipTM with itself; cf-af3 writes 0 to 100 and its pTM.
        chain_plddt=[value / 100.0 for value in fold["chains_plddt"]],
        chain_pair_iptm=pair_iptm.tolist(),
        has_clash=fold["has_clash"],
    )
    structure = Structure(
        structure=sample["structure"], b_factor_type=BFactorType.PLDDT, metrics=metrics, source="protenix-prediction"
    )
    return align_with_input(
        structure,
        comp.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=sent,
        msa_subsampling=MSASubsampling(mode="stochastic", max_rows=PROTENIX_MSA_MAX_ROWS),
    )
