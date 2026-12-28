"""proto_tools/tools/structure_prediction/chai1/chai1.py.

Protein structure prediction using Chai1.
"""

import logging
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, ClassVar, cast

import numpy as np
from pydantic import field_validator

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.backends.colabfold import COLABFOLD
from proto_tools.utils.progress import progress_bar

logger = logging.getLogger(__name__)

# chai-lab's per-recycle subsample size (subsample_and_reorder_msa_feats_n_mask select_n_rows).
CHAI1_RECYCLE_SUBSAMPLE_ROWS = 4096
# chai-lab's row quota for the uniref90 source every written MSA row is tagged with.
CHAI1_UNIREF90_QUOTA_ROWS = 10_000

from proto_tools.entities.ligands import Fragment
from proto_tools.entities.structures import MSASubsampling
from proto_tools.entities.structures.structure import BFactorType, Structure
from proto_tools.tools.structure_prediction.chai1.helpers import (
    complex_to_fasta,
    count_chai1_tokens,
    glycan_sugars_and_bonds,
    write_msa_pqt,
)
from proto_tools.tools.structure_prediction.chai1.helpers import (
    hash_sequence as _hash_sequence,
)
from proto_tools.tools.structure_prediction.msa_plan import (
    SentMSA,
    chain_base_rows,
    has_homolog_rows,
    protein_chain_msas,
    unpaired_depth_rows,
)
from proto_tools.tools.structure_prediction.prediction_job import AF3JobJSON, InlineMSA, colabfold_job
from proto_tools.tools.structure_prediction.shared_data_models import (
    Complex,
    MSAStructurePredictionConfig,
    StructurePredictionInput,
    StructurePredictionOutput,
    align_with_input,
    resolve_chain_ids,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField, ToolInstance, extract_msa_sequences
from proto_tools.utils.tool_io import Metrics, MetricSpec


# ============================================================================
# Data Models
# ============================================================================
# Input:
class Chai1Input(StructurePredictionInput):
    """Input object for Chai1 structure prediction.

    Provide proteins, ligands, and glycans for 3D structure prediction with Chai1.

    Inherits from ``StructurePredictionInput``.

    Attributes:
        complexes (list[Complex]): List of complexes to predict
            structures for. Inherited from ``StructurePredictionInput``. Each complex
            can contain multiple chains of proteins, ligands, and/or glycans. Total
            token count per complex must not exceed 2,048 (see ``Note`` below).
        msas (list[ComplexMSAs] | None): Pre-computed MSAs, one
            entry per complex. Each entry is a ``ComplexMSAs`` (per-chain MSAs keyed by
            chain index); ``paired=True`` marks rows taxonomy-aligned across chains. Populated by preprocess() or supplied directly.
            Default: None.

    Note:
        Chai1 supports entity types: ``"protein"``, ``"ligand"``, and ``"glycan"``.
        DNA and RNA are not supported. Entity types are automatically inferred if
        not explicitly provided. The 2,048-token cap is a hard model constraint;
        ligands and glycans cost 1 token per heavy atom.
    """

    # Chai1 supports proteins, ligands, and glycans (no DNA/RNA)
    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]] = {"protein", "ligand", "glycan"}
    ALLOWS_CHAIN_MODIFICATIONS = False

    @field_validator("complexes")
    @classmethod
    def validate_token_count(cls, complexes: list[Complex]) -> list[Complex]:
        """Reject complexes that exceed Chai-1's 2048-token limit."""
        for comp_idx, comp in enumerate(complexes):
            n_tokens = count_chai1_tokens(comp.chains)
            if n_tokens > 2048:
                raise ValueError(f"Complex {comp_idx} has {n_tokens} tokens, exceeding Chai-1's 2048-token limit.")
        return complexes


class Chai1Metrics(Metrics):
    """Per-structure metrics emitted by Chai-1 prediction.

    Metrics documented in ``metric_spec``:
        avg_plddt (float): Average predicted LDDT score (0-1). Always present.
        ptm (float): Predicted TM-score (0-1). Always present.
        iptm (float): Interface predicted TM-score (0-1). Always present.
        avg_pae (float): Average predicted aligned error. Always present.
        pae (list[list[float]]): Full per-token PAE matrix in Å. Present when include_pae_matrix=True.
        confidence_score (float): Chai-1 confidence score. Always present.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "avg_plddt": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "ptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "iptm": {"availability": "always", "type": "float", "min": 0.0, "max": 1.0, "better_values_are": "higher"},
        "avg_pae": {"availability": "always", "type": "float", "min": 0.0, "max": None, "better_values_are": "lower"},
        "pae": {
            "availability": "when include_pae_matrix=True",
            "type": "list[list[float]]",
            "min": 0.0,
            "max": None,
            "better_values_are": "lower",
        },
        "confidence_score": {
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "better_values_are": "higher",
        },
    }
    primary_metric: str | None = "avg_plddt"


# Output:
class Chai1Output(StructurePredictionOutput):
    """Chai-1 prediction output.

    Attributes:
        structures (list[Structure]): Predicted structures, each carrying a
            :class:`Chai1Metrics` instance on ``.metrics``.
    """


# Config:
class Chai1Config(MSAStructurePredictionConfig):
    """Configuration object for Chai1 structure prediction.

    Configure Chai1 prediction for protein, ligand, and glycan complexes.

    Inherits from ``MSAStructurePredictionConfig``.

    Attributes:
        use_esm_embeddings (bool): Whether to use ESM (Evolutionary Scale Modeling)
            embeddings for improved predictions. ESM embeddings provide evolutionary
            context from large-scale protein language models, typically improving
            prediction quality. Independent of ``use_msa``; both can be enabled
            together and Chai-1 conditions on the ESM embeddings and the MSA
            simultaneously. Default: ``True``.

        num_trunk_recycles (int): Number of iterative refinement passes through
            the trunk network. Higher values produce more refined structures but
            increase computation time. Typical range: 0-10. Must be at least 0.
            Default: 3.

        num_diffn_timesteps (int): Number of denoising steps in the diffusion process.
            Higher values produce more refined structures but are slower. Typical
            range: 100-500. Must be at least 1. Default: 200.

        num_diffn_samples (int): Number of independent structure samples to generate
            per complex via the diffusion process. Only the best sample (by confidence)
            is returned. Higher values explore more conformational space but increase
            computation time. Must be at least 1. Default: 5.

        num_trunk_samples (int): Number of independent trunk forward passes per
            diffusion sample. Increases diversity in structure generation. Must be
            at least 1. Default: 1.

        low_memory (bool): Stream MSA + template features per sample to reduce
            peak GPU memory at the cost of speed. Default: True.

        recycle_msa_subsample (int): Any positive value turns on chai-lab's random
            4096-row MSA subsample on every recycle, for diversity; the value itself
            sets no depth. 0 disables (default).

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

        include_pae_matrix (bool): Inherited. Default: ``False``.

        device: Device to run the model on (``"cuda"``, ``"cpu"``). Inherited
            from ``StructurePredictionConfig``. Default: ``"cuda"``.

        verbose: Whether to print status messages during execution. Inherited
            from ``StructurePredictionConfig``. Default: ``False``.

        timeout (int | None): Maximum execution time in seconds. ``None`` waits indefinitely. Default: 1200.

    Note:
        Chai-1 caps each complex at 2,048 tokens (1 per amino acid, 1 per heavy
        atom for ligands and glycans). Higher refinement parameters
        (``num_trunk_recycles``, ``num_diffn_timesteps``) improve quality but
        significantly increase runtime.
    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, COLABFOLD: {"cuda", "mps"}}

    use_esm_embeddings: bool = ConfigField(
        title="Use ESM Embeddings",
        default=True,
        description="Whether to use ESM embeddings for improved predictions",
        backend_incompatible_values={COLABFOLD: (False,)},
    )

    num_trunk_recycles: int = ConfigField(
        title="Number of Trunk Recycles",
        default=3,
        ge=0,
        description="Iterative refinement passes through the trunk network. Higher = more accurate but slower.",
        backend_incompatible_values={COLABFOLD: (0,)},
    )
    num_diffn_timesteps: int = ConfigField(
        title="Number of Diffusion Timesteps",
        default=200,
        ge=1,
        description="Denoising steps in the diffusion process. Higher = more refined but slower.",
    )
    num_diffn_samples: int = ConfigField(
        title="Number of Diffusion Samples",
        default=5,
        ge=1,
        description="Structure samples per complex; best by confidence is kept. Higher = more thorough but slower.",
    )
    num_trunk_samples: int = ConfigField(
        title="Number of Trunk Samples",
        default=1,
        ge=1,
        description="Independent trunk forward passes per diffusion sample (adds sample diversity).",
    )
    low_memory: bool = ConfigField(
        title="Low Memory Mode",
        default=True,
        description="Stream features per sample to reduce peak GPU memory at the cost of speed.",
        ignored_by=(COLABFOLD,),
    )
    recycle_msa_subsample: int = ConfigField(
        title="Recycle MSA Subsample",
        default=0,
        ge=0,
        description="Positive enables chai-lab's random 4096-row MSA subsample per recycle; 0 disables.",
    )
    timeout: int | None = ConfigField(
        title="Timeout",
        default=1200,
        ge=1,
        description="Maximum execution time in seconds",
        include_in_key=False,
    )

    def incompatible_backend_reason(self, backend: str, device: str) -> str | None:
        """Refuse a per-recycle MSA subsample, which ``cf-af3`` never draws for Chai-1."""
        if backend == COLABFOLD and self.recycle_msa_subsample > 0:
            return (
                f"recycle_msa_subsample={self.recycle_msa_subsample} is not implemented for backend "
                "'colabfold', which draws no MSA rows per recycle for Chai-1"
            )
        return super().incompatible_backend_reason(backend, device)

    @classmethod
    def minimal(cls, **kwargs: Any) -> "Chai1Config":
        """One diffusion sample over 20 timesteps and one trunk recycle (defaults: 5, 200, 3).

        The device, seed and placement tests only need the model to load and run, so one
        sample through a short diffusion schedule tests the same thing as the full one.

        Args:
            **kwargs (Any): Field values passed to the config constructor; they take precedence.

        Returns:
            Chai1Config: Config with cheap-mode sampling applied.
        """
        kwargs.setdefault("num_trunk_recycles", 1)
        kwargs.setdefault("num_diffn_timesteps", 20)
        kwargs.setdefault("num_diffn_samples", 1)
        return cast("Chai1Config", super().minimal(**kwargs))


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return Chai1Input(complexes=["MKTL"])  # type: ignore[list-item]


@tool(
    key="chai1-prediction",
    label="Chai1 Structure Prediction",
    category="structure_prediction",
    input_class=Chai1Input,
    config_class=Chai1Config,
    output_class=Chai1Output,
    metrics_class=Chai1Metrics,
    description="Multi-modal structure prediction using Chai1",
    uses_gpu=True,
    example_input=example_input,
    iterable_input_fields=["complexes", "msas"],
    iterable_output_field="structures",
    max_chunk_size=1,
    cacheable=True,
    stochastic=True,
)
def run_chai1(inputs: Chai1Input, config: Chai1Config, instance: Any = None) -> Chai1Output:
    """Predict 3D structures using Chai1 multi-modal model.

    Uses Chai1, a diffusion-based model, to predict 3D structures of proteins,
    ligands, glycans, and their complexes. Runs via local GPU execution in
    isolated Python environments.

    Args:
        inputs (Chai1Input): Validated input containing one or more complexes to
            predict structures for. Each complex must be ≤ 2,048 tokens total.
        config (Chai1Config): Validated Chai1 configuration specifying ESM embeddings,
            MSA settings, refinement parameters, and execution options.

        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        Chai1Output: Structured output containing:
            - ``structures``: List of ``Structure`` instances, one per input complex
            - Each structure includes coordinates and confidence metrics:
                avg_plddt: Average per-residue confidence (pLDDT) across all residues.
                    Range: 0-1. Interpretation:

                    - ``> 0.9``: Very high confidence
                    - ``0.7-0.9``: High confidence
                    - ``0.5-0.7``: Low confidence
                    - ``< 0.5``: Very low confidence

                    This is the primary quality metric for Chai1 predictions.

                ptm: Predicted Template Modeling score measuring overall
                    structural accuracy. Range: 0.0-1.0. Higher values indicate better
                    predicted structures.

                iptm: Interface PTM score measuring confidence in inter-chain
                    interfaces. Range: 0.0-1.0. Higher values indicate more confident
                    predictions of chain-chain interactions. Only meaningful for multi-chain
                    complexes.

                confidence_score: Overall confidence score combining
                    multiple quality metrics. Higher values indicate more reliable predictions.

    Raises:
        ValueError: If total tokens exceed 2,048, if entity types are invalid
            (only ``"protein"``, ``"ligand"``, ``"glycan"`` supported), or if
            sequences are empty.
        RuntimeError: If model loading, embedding generation, or prediction fails.
        ImportError: If required dependencies (``chai-lab``, ``torch``) are not installed.

    See Also:
        - Chai1 GitHub: https://github.com/chaidiscovery/chai-lab
        - Chai1 paper: https://www.biorxiv.org/content/10.1101/2024.10.10.615955

    Example:
        >>> inputs = Chai1Input(complexes=[["MVLSPADKTNVKAAW", "GSSGSSGSS"]])
        >>> config = Chai1Config(use_esm_embeddings=True, num_trunk_recycles=3, verbose=True)
        >>> result = run_chai1(inputs, config)
        >>> print(f"Average pLDDT: {result.structures[0].metrics.avg_plddt:.2f}")

    Note:
        - Chai1 processes each complex independently and sequentially
        - ESM embeddings generally improve prediction quality
        - Does not support DNA or RNA (use Boltz2 for nucleic acids)
    """
    base_seed = config.seed if config.seed is not None else config.get_random_int()
    # Advance the seed per complex so duplicate inputs get distinct seeds.
    results = [
        run_chai1_on_complex(
            comp=comp,
            config=config,
            complex_msas=inputs.msas[dispatch_idx] if inputs.msas else None,
            instance=instance,
            seed=base_seed + dispatch_idx,
        )
        for dispatch_idx, comp in enumerate(
            progress_bar(
                inputs.complexes, desc="Folding structures (Chai-1)", unit="complex", total=len(inputs.complexes)
            )
        )
    ]
    return Chai1Output(
        structures=results,
    )


def _generate_fasta_content(comp: Complex) -> str:
    """Generate FASTA content from a typed Complex."""
    return complex_to_fasta(comp.chains)


def run_chai1_on_complex(
    comp: Complex,
    config: Chai1Config,
    complex_msas: Any = None,
    instance: Any = None,
    seed: int | None = None,
) -> Structure:
    """Run Chai1 structure prediction on a single complex.

    ``run_chai1`` calls this function sequentially for each input complex.

    Args:
        comp (Complex): The complex to fold.
        config (Chai1Config): Chai1 configuration.
        complex_msas (Any): Pre-computed ``ComplexMSAs`` for this complex, keyed by
            chain index. Row N across chains pairs by taxonomy when ``paired``.
        instance (Any): Optional ToolInstance for persistent execution.
        seed (int | None): Per-complex seed forwarded to the standalone. When ``None``,
            falls back to ``config.seed``.
    """
    if seed is None:
        seed = config.seed
    if config.backend == COLABFOLD:
        seed = seed if seed is not None else config.get_random_int()
        return _run_on_colabfold(config, comp, complex_msas, instance, seed)
    # Local GPU execution via venv subprocess
    logger.debug("Using local GPU for Chai1 structure prediction...")

    # Create temporary directory for inputs and outputs
    with tempfile.TemporaryDirectory() as temp_dir:
        # Generate FASTA content
        fasta_content = _generate_fasta_content(comp)

        # Write input file
        input_file = os.path.join(temp_dir, "input.fasta")
        with open(input_file, "w") as f:
            f.write(fasta_content)

        output_dir = os.path.join(temp_dir, "output")
        os.makedirs(output_dir, exist_ok=True)

        # Honor MSAs whenever present: auto-generated when use_msa=True, or supplied
        # by the caller (always respected regardless of use_msa).
        pqt_dir = os.path.join(temp_dir, "msa_pqt")
        os.makedirs(pqt_dir, exist_ok=True)
        chain_msas = chai1_chain_msas(comp, complex_msas)
        written = {}
        for msa in chain_msas.values():
            written[msa.sequence_hash] = os.path.join(pqt_dir, f"{msa.sequence_hash}.aligned.pqt")
            write_msa_pqt(
                msa.rows,
                written[msa.sequence_hash],
                comments=msa.ids,
                pairing_keys=[str(i) for i in range(msa.paired_rows)] + [""] * (len(msa.rows) - msa.paired_rows)
                if msa.paired_rows
                else None,
            )
        msa_sent = {index: msa.sent for index, msa in chain_msas.items()}
        msa_directory = pqt_dir if written else None

        # Prepare input data for inference script
        input_data = {
            "operation": "predict",
            "fasta_file": input_file,
            "output_dir": output_dir,
            "use_esm_embeddings": config.use_esm_embeddings,
            "msa_directory": msa_directory,
            "num_trunk_recycles": config.num_trunk_recycles,
            "num_diffn_timesteps": config.num_diffn_timesteps,
            "num_diffn_samples": config.num_diffn_samples,
            "num_trunk_samples": config.num_trunk_samples,
            "low_memory": config.low_memory,
            "recycle_msa_subsample": config.recycle_msa_subsample,
            "seed": seed,
            "include_pae_matrix": config.include_pae_matrix,
        }

        # Call the inference script with the venv activated
        input_data["device"] = config.device
        input_data["verbose"] = config.verbose
        result = ToolInstance.dispatch(
            "chai1",
            input_data,
            instance=instance,
            config=config,
        )

        cif_output = result["cif_output"]

    structure = Structure(
        structure=cif_output,
        b_factor_type=BFactorType.PLDDT,
        metrics=Chai1Metrics(**result["metrics"]),
        source="chai1-prediction",
    )
    return align_with_input(
        structure,
        comp.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        msa_subsampling=(
            # chai-lab treats any positive value as a switch for its fixed 4096-row per-recycle draw.
            MSASubsampling(mode="stochastic", max_rows=CHAI1_RECYCLE_SUBSAMPLE_ROWS)
            if config.recycle_msa_subsample > 0
            # Every row is tagged uniref90, whose chai-lab quota keeps the first 10,000.
            else MSASubsampling(mode="deterministic", max_rows=CHAI1_UNIREF90_QUOTA_ROWS)
        ),
    )


@dataclass(frozen=True)
class Chai1ChainMSA:
    """The MSA rows one protein chain is given, as chai-lab's ``.aligned.pqt`` holds them.

    Attributes:
        sequence_hash (str): The chain's sequence hash, which names its ``.aligned.pqt``.
        rows (list[str]): The rows, query first: the base alignment, then the unpaired depth.
        ids (list[str]): Each row's identifier.
        paired_rows (int): Leading rows that pair across chains by index; 0 when none pair.
        sent (SentMSA): What the chain was sent.
    """

    sequence_hash: str
    rows: list[str]
    ids: list[str]
    paired_rows: int
    sent: SentMSA


def chai1_chain_msas(comp: Complex, complex_msas: Any) -> dict[int, Chai1ChainMSA]:
    """Return the rows each protein chain is given, keyed by chain index. Both backends send these.

    Chai-1 reads one alignment per distinct sequence, so identical chains share the last such
    chain's rows. A chain with no rows and no identical chain that has them is left out.

    Args:
        comp (Complex): The complex to fold.
        complex_msas (Any): Pre-computed ``ComplexMSAs`` for this complex, or None.

    Returns:
        dict[int, Chai1ChainMSA]: Each protein chain's rows that has any.
    """
    bundle_paired = complex_msas is not None and complex_msas.paired
    by_hash: dict[str, Chai1ChainMSA] = {}
    hashes: dict[int, str] = {}
    for chain in protein_chain_msas(comp.chains, complex_msas):
        sequence_hash = hashes[chain.index] = _hash_sequence(chain.chain.sequence.upper())
        base, unpaired, pairs = chain_base_rows(chain, bundle_paired)
        if base is None:
            continue
        sequences, ids = extract_msa_sequences(base, 0)
        depth = unpaired_depth_rows(sequences, unpaired)
        by_hash[sequence_hash] = Chai1ChainMSA(
            sequence_hash=sequence_hash,
            rows=sequences + [row for row, _id in depth],
            ids=ids + [row_id for _row, row_id in depth],
            paired_rows=len(sequences) if pairs else 0,
            sent=SentMSA(rows=len(sequences), unpaired_rows=len(depth), paired=pairs),
        )
    chain_msas = {index: by_hash[h] for index, h in hashes.items() if h in by_hash}
    return _report_unpaired_blocks(comp, chain_msas)


def _report_unpaired_blocks(comp: Complex, chain_msas: dict[int, Chai1ChainMSA]) -> dict[int, Chai1ChainMSA]:
    """Mark every chain unpaired when one with homologs has no paired rows, and warn which chains lost pairing.

    chai-lab pairs a key only when every chain with an MSA has it, so a chain sent rows without
    pairing keys leaves its key step pairing nothing. The keyed chains' rows still sit in file
    order, so they may line up by position anyway; the report calls them unpaired because no row
    is matched across chains.
    """
    sent = {index: msa.sent for index, msa in chain_msas.items()}
    unpaired_only = [index for index, record in sent.items() if has_homolog_rows(record) and not record.paired]
    if not unpaired_only:
        return chain_msas
    paired = [index for index, record in sent.items() if record.paired]
    if paired:
        chain_ids = resolve_chain_ids(comp.chains)
        kept = ", ".join(chain_ids[index] for index in paired)
        blocking = ", ".join(chain_ids[index] for index in unpaired_only)
        has = "chain {} has" if len(unpaired_only) == 1 else "chains {} have"
        logger.warning(
            "Chai-1 will not pair MSA rows across chains %s: %s only unpaired MSA rows, and Chai-1 "
            "pairs rows only when every chain with an MSA has paired rows. To keep %s paired, give %s "
            "a paired alignment or no MSA.",
            kept,
            has.format(blocking),
            kept,
            blocking,
        )
    return {index: replace(msa, sent=replace(msa.sent, paired=False)) for index, msa in chain_msas.items()}


def colabfold_chai1_job(
    comp: Complex, complex_msas: Any, name: str, seeds: list[int]
) -> tuple[AF3JobJSON, dict[int, SentMSA]]:
    """Build the ``cf-af3`` job for one complex, with the rows the reference's ``.aligned.pqt`` files hold.

    A chain that pairs sends its keyed rows as paired and its depth beneath the query as unpaired;
    ``cf-af3`` then keys the paired rows by index, as the reference does. Every other row is tagged
    UniRef90, as the reference tags it. Ligands go by SMILES, as chai-lab builds every ligand, and a
    glycan becomes a ligand of its sugars bonded as chai-lab bonds them.

    Args:
        comp (Complex): The complex to fold.
        complex_msas (Any): Pre-computed ``ComplexMSAs`` for this complex, or None.
        name (str): The job's name.
        seeds (list[int]): ``modelSeeds``, one per trunk sample.

    Returns:
        tuple[AF3JobJSON, dict[int, SentMSA]]: The job, and what each protein chain was sent.
    """
    chain_msas = chai1_chain_msas(comp, complex_msas)
    inline = {
        index: InlineMSA(
            unpaired=[msa.rows[0], *msa.rows[msa.paired_rows :]] if msa.paired_rows else msa.rows,
            paired=msa.rows[: msa.paired_rows] if msa.paired_rows else None,
            header_prefix="UniRef",
        )
        for index, msa in chain_msas.items()
    }
    job = colabfold_job(comp, name, seeds, inline)
    chain_ids = resolve_chain_ids(comp.chains)
    for index, chain in enumerate(comp.chains):
        if isinstance(chain, Fragment):
            job["sequences"][index] = {"ligand": {"id": chain_ids[index], "smiles": chain.smiles}}
        elif chain.entity_type == "glycan":
            sugars, bonds = glycan_sugars_and_bonds(chain.sequence)
            job["sequences"][index] = {"ligand": {"id": chain_ids[index], "ccdCodes": sugars}}
            job.setdefault("bondedAtomPairs", []).extend(
                [
                    [chain_ids[index], bond.parent + 1, bond.parent_atom],
                    [chain_ids[index], bond.child + 1, bond.child_atom],
                ]
                for bond in bonds
            )
    return job, {index: msa.sent for index, msa in chain_msas.items()}


# chai-lab's clash test: atoms closer than this, between two polymer chains...
_CLASH_DISTANCE = 1.1
# ...flag the complex when a chain pair has this many...
_MAX_CLASHES = 100
# ...or this fraction of either chain's atoms.
_MAX_CLASH_RATIO = 0.5


def _chai1_structure_scores(cif: str) -> tuple[float, bool]:
    """Return chai-lab's pLDDT (0 to 1) and inter-chain clash flag for a predicted structure.

    The pLDDT is a mean over tokens of each token's atom mean, where an amino acid is one token and
    every other atom its own. The clash flag is chai-lab's: two polymer chains clash with 100 or more
    atom pairs closer than 1.1 Angstrom, or as many as half of either chain's atoms.
    """
    import gemmi

    structure = gemmi.make_structure_from_block(gemmi.cif.read_string(cif).sole_block())
    model = structure[0]
    tokens: list[float] = []
    atoms_per_chain: Counter[str] = Counter()
    polymer: set[str] = set()
    for chain in model:
        for residue in chain:
            b_factors = [atom.b_iso for atom in residue]
            atoms_per_chain[chain.name] += len(b_factors)
            if gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                polymer.add(chain.name)
                tokens.append(float(np.mean(b_factors)))
            else:
                tokens.extend(b_factors)
    search = gemmi.NeighborSearch(model, structure.cell, 5).populate()
    clashes: Counter[tuple[str, str]] = Counter()
    for chain in model:
        if chain.name not in polymer:
            continue
        for residue in chain:
            for atom in residue:
                for mark in search.find_atoms(atom.pos, "\0", radius=_CLASH_DISTANCE):
                    other = mark.to_cra(model)
                    pair = (chain.name, other.chain.name)
                    if pair[1] in polymer and pair[1] > pair[0] and other.atom.pos.dist(atom.pos) < _CLASH_DISTANCE:
                        clashes[pair] += 1
    clash = any(
        count >= _MAX_CLASHES
        or count / max(atoms_per_chain[a], 1) >= _MAX_CLASH_RATIO
        or count / max(atoms_per_chain[b], 1) >= _MAX_CLASH_RATIO
        for (a, b), count in clashes.items()
    )
    return float(np.mean(tokens)) / 100.0, clash


def _colabfold_sample_metrics(sample: dict[str, Any], include_pae_matrix: bool) -> dict[str, Any]:
    """Return Chai-1's metrics for one ``cf-af3`` sample, with chai-lab's pLDDT, clash test and score."""
    summary, pae = sample["summary"], sample["confidences"]["pae"]
    avg_plddt, clash = _chai1_structure_scores(sample["structure"])
    ptm, iptm = float(summary["ptm"]), float(summary.get("iptm") or 0.0)  # chai-lab's ipTM is 0 for one chain
    metrics: dict[str, Any] = {
        "avg_plddt": avg_plddt,
        "ptm": ptm,
        "iptm": iptm,
        "avg_pae": float(np.mean(pae)),
        "confidence_score": 0.2 * ptm + 0.8 * iptm - 100.0 * clash,
    }
    if include_pae_matrix:
        metrics["pae"] = pae
    return metrics


def _run_on_colabfold(config: Chai1Config, comp: Complex, complex_msas: Any, instance: Any, seed: int) -> Structure:
    """Fold one complex with ``cf-af3 --model=chai1`` and report Chai-1's metrics.

    Each trunk sample is a seed, ``seed + i``, as chai-lab seeds its trunk samples. The worker
    turns the settings sent here into ``cf-af3`` flags.
    """
    seeds = [seed + index for index in range(config.num_trunk_samples)]
    job, msa_sent = colabfold_chai1_job(comp, complex_msas, "complex", seeds)
    result = ToolInstance.dispatch(
        "chai1",
        {
            "job": job,
            "device": config.device,
            "seeds": seeds,
            "num_trunk_recycles": config.num_trunk_recycles,
            "num_diffn_timesteps": config.num_diffn_timesteps,
            "num_diffn_samples": config.num_diffn_samples,
        },
        instance=instance,
        config=config,
    )
    # The best sample by chai-lab's own score, as the reference keeps: cf-af3 ranks by AlphaFold 3's.
    sample, metrics = max(
        ((sample, _colabfold_sample_metrics(sample, config.include_pae_matrix)) for sample in result["samples"]),
        key=lambda scored: scored[1]["confidence_score"],
    )
    structure = Structure(
        structure=sample["structure"],
        b_factor_type=BFactorType.PLDDT,
        metrics=Chai1Metrics(**metrics),
        source="chai1-prediction",
    )
    return align_with_input(
        structure,
        comp.chains,
        complex_msas=complex_msas,
        report_msa=True,
        msa_sent=msa_sent,
        msa_subsampling=MSASubsampling(mode="deterministic", max_rows=CHAI1_UNIREF90_QUOTA_ROWS),
    )
