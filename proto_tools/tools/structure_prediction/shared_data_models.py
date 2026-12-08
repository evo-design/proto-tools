"""proto_tools/tools/structure_prediction/shared_data_models.py.

Shared data models (configs, outputs) and helpers for structure prediction tools.

Chain-ID convention (see ``resolve_chain_ids`` / ``align_with_input``):
a predicted structure's chain IDs match the input ``Complex`` — explicit ``id``
when set, else positional ``chain_label(i)``; PDB tools are single-character only.
"""

import logging
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from proto_tools.entities.complex import CHAIN_IDS as CHAIN_IDS
from proto_tools.entities.complex import Chain as Chain
from proto_tools.entities.complex import ChainModification as ChainModification
from proto_tools.entities.complex import Complex as Complex
from proto_tools.entities.complex import chain_label as chain_label
from proto_tools.entities.ligands import Fragment, count_heavy_atoms_for_ccd
from proto_tools.entities.msa import MSA, PairedMSA
from proto_tools.entities.structures import Structure
from proto_tools.entities.structures.msa_conditioning import MSABundleSource, MSASearchSource, MSASubsampling
from proto_tools.tools.sequence_alignment.mmseqs2.homology_search import (
    Mmseqs2HomologySearchConfig,
)
from proto_tools.utils import (
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    GradientResult,
    InputField,
    detect_sequence_type,
    format_sequence_for_error,
)

if TYPE_CHECKING:
    from proto_tools.tools.structure_prediction.msa_plan import SentMSA

logger = logging.getLogger(__name__)


class StructureGradientResult(GradientResult):
    """One evaluated item whose backend also predicted a structure.

    The structure belongs to the item, not the call, so it lives inside the result: a batch split
    across workers reassembles one structure per input rather than whichever one finished last.

    Attributes:
        structure (Structure): Structure predicted while evaluating this item.
    """

    structure: Structure = Field(
        title="Predicted Structure",
        description="Structure predicted for this item during its forward pass.",
    )


class ComplexMSAs(BaseModel):
    """MSAs for one complex's protein chains, keyed by chain index.

    ``paired`` marks the per-chain MSAs as row-aligned across chains by taxonomy
    (row N of every chain is the same organism), which lets downstream predictors
    engage cross-chain pairing. Unpaired MSAs are independent per chain. A bare
    ``dict[int, MSA]`` supplied to ``StructurePredictionInput.msas`` is coerced to
    an unpaired ``ComplexMSAs``.

    Attributes:
        per_chain (dict[int, MSA]): Chain index (position in ``Complex.chains``)
            → its MSA. When ``paired`` is ``True`` these are the row-aligned paired MSAs.
        paired (bool): Whether the per-chain MSAs are row-aligned across chains.
            When ``True``, all chains must share the same row count.
        unpaired_per_chain (dict[int, MSA] | None): For paired heterocomplexes only,
            each chain's deep *unpaired* MSA (independent homologs), retained alongside
            the paired rows so predictors can use full per-chain depth. A chain with rows
            here but none in ``per_chain`` is sent them as unpaired depth, never paired by
            row (RF3 still pairs rows whose headers share a ``TaxID=``). ``None`` otherwise.
        source (MSABundleSource): Where the bundle came from: ``supplied`` by the caller,
            ``colabfold_server`` (ColabFold's hosted MSA API), ``local_mmseqs2`` (MMseqs2 against a
            local database).
        requested_chain_indices (list[int] | None): Protein-chain indices for which
            an MSA was requested. None derives them from the chains with rows.
    """

    model_config = ConfigDict(extra="forbid")

    per_chain: dict[int, MSA] = Field(description="Chain index → MSA for each protein chain.")
    paired: bool = Field(default=False, description="Whether rows are taxonomy-aligned across chains.")
    unpaired_per_chain: dict[int, MSA] | None = Field(
        default=None,
        title="Unpaired Per-Chain MSAs",
        description="Deep per-chain unpaired MSAs retained alongside paired rows; set only for paired heterocomplexes.",
    )
    source: MSABundleSource = Field(
        default="supplied",
        title="Source",
        description="Bundle origin: caller-supplied, ColabFold server, or local MMseqs2 search.",
    )
    requested_chain_indices: list[int] | None = Field(
        default=None,
        title="Requested Chain Indices",
        description="Protein-chain indices for which an MSA was requested; None derives them from present rows.",
    )

    @model_validator(mode="after")
    def _validate_paired_row_counts(self) -> "ComplexMSAs":
        """A paired complex's chain MSAs must form a valid (row-aligned) PairedMSA."""
        if self.paired:
            PairedMSA(msas=list(self.per_chain.values()))
        return self

    def as_paired_msa(self) -> PairedMSA:
        """Return the chain MSAs in chain-index order as a general :class:`PairedMSA`."""
        return PairedMSA(msas=[self.per_chain[idx] for idx in sorted(self.per_chain)])


class StructurePredictionInput(BaseToolInput):
    """Input object for structure prediction models.

    Specify one or more biological complexes. Validation converts the input to a
    list of ``Complex`` instances.

    Supports multiple input formats:

    - List of ``Complex`` instances (explicit format)
    - List of sequence strings (each treated as a single-chain complex)
    - List of lists of sequences (each sublist treated as a multi-chain complex)

    Attributes:
        complexes (list[Complex]): List of complexes to predict
            structures for. Each complex contains one or more chains with their
            corresponding entity types. After validation, always a list of
            ``Complex`` instances regardless of input format.

        msas (list[ComplexMSAs] | None): Pre-computed MSAs, one
            :class:`ComplexMSAs` per complex (parallel to ``complexes``). A bare
            ``dict[int, MSA]`` per entry is accepted and coerced to an unpaired
            ``ComplexMSAs``. Populated by ``Config.preprocess()`` via MMseqs2
            homology search, or supplied directly to skip MSA generation. Default: ``None``.

        SUPPORTED_ENTITY_TYPES: Set of entity types supported by this tool.
            Must be defined by subclasses. Valid options: "protein", "dna", "rna",
            "ligand", "glycan".

    Examples:
        >>> # Single-chain complexes (entity types auto-inferred)
        >>> inputs = StructurePredictionInput(complexes=["MVLSPADKTN", "ACDEFGHIKL"])
        >>>
        >>> # Multi-chain complex (entity types auto-inferred)
        >>> inputs = StructurePredictionInput(complexes=[["MVLSPADKTN", "ACDEFGHIKL"]])
        >>>
        >>> # Explicit format with entity types using Chain objects
        >>> complex1 = Complex(
        ...     chains=[
        ...         Chain(sequence="MVLSPADKTN", entity_type="protein"),
        ...         Chain(sequence="ATCGATCG", entity_type="dna"),
        ...     ]
        ... )
        >>> inputs = StructurePredictionInput(complexes=[complex1])
        >>>
        >>> # Explicit format with entity types using dictionaries
        >>> complex2 = Complex(
        ...     chains=[
        ...         {"sequence": "MVLSPADKTN", "entity_type": "protein"},
        ...         {"sequence": "ATCGATCG", "entity_type": "dna"},
        ...     ]
        ... )
        >>> inputs = StructurePredictionInput(complexes=[complex2])

    Note:
        All input formats are automatically normalized to ``List[Complex]``
        during validation for consistent downstream processing.

        Subclasses must define SUPPORTED_ENTITY_TYPES to specify which entity types
        are supported by the structure prediction tool.
    """

    # Subclasses must define this
    SUPPORTED_ENTITY_TYPES: ClassVar[set[str]]
    ALLOWS_CHAIN_MODIFICATIONS: ClassVar[bool]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Validate that subclasses define required class attributes."""
        super().__init_subclass__(**kwargs)
        if not hasattr(cls, "SUPPORTED_ENTITY_TYPES"):
            raise TypeError(
                f"{cls.__name__} must define SUPPORTED_ENTITY_TYPES class attribute. "
                f"Example: SUPPORTED_ENTITY_TYPES = {{'protein', 'dna', 'rna'}}"
            )

        if not hasattr(cls, "ALLOWS_CHAIN_MODIFICATIONS"):
            raise TypeError(
                f"{cls.__name__} must define ALLOWS_CHAIN_MODIFICATIONS class attribute. "
                f"Example: ALLOWS_CHAIN_MODIFICATIONS = True"
            )

    complexes: list[Complex] = InputField(
        title="Complexes",
        description="List of complexes to predict structure for containing chains and entity types.",
    )
    msas: list[ComplexMSAs] | None = InputField(
        default=None,
        title="MSAs",
        description="Per-complex MSAs; a bare dict[int, MSA] is coerced to an unpaired ComplexMSAs.",
    )

    @field_validator("msas", mode="before")
    @classmethod
    def _coerce_msas(cls, value: Any) -> Any:
        """Accept a bare ``dict[int, MSA]`` per complex; wrap it as an unpaired ``ComplexMSAs``.

        A serialized ``ComplexMSAs`` (``{"per_chain": ..., "paired": ...}``, e.g. from a
        ``model_dump`` round-trip) is left for Pydantic to validate; only a bare chain dict
        (no ``per_chain`` key) is wrapped.
        """
        if not isinstance(value, list):
            return value  # let Pydantic raise the canonical "should be a list" error
        return [
            ComplexMSAs(per_chain=entry) if isinstance(entry, dict) and "per_chain" not in entry else entry
            for entry in value
        ]

    @model_validator(mode="after")
    def _broadcast_parallel_fields(self) -> "StructurePredictionInput":
        """Normalize any broadcastable parallel field (e.g. ``binder_chain``) to one-per-complex.

        Runs before subclass ``after`` validators (base-first MRO order), so a subclass that
        consumes a broadcastable field (e.g. ``Boltz2AffinityInput.validate_affinity_binders``)
        always sees it already aligned 1:1 with ``complexes``.
        """
        return self.broadcast_parallel_fields("complexes")  # type: ignore[return-value]

    @classmethod
    def item_cost(cls, item: Complex) -> float:
        """Cost ~ total residues across all chains in the complex."""
        return float(item.sum_of_chain_lengths())

    @field_validator("complexes", mode="before", check_fields=False)
    @classmethod
    def normalize_complexes(cls, value: Any) -> Any:
        """Validate and normalize complex specifications from raw input."""
        if value is None:
            raise ValueError("Input cannot be None")

        # If the value is not a list, convert it to a list
        if not isinstance(value, list):
            value = [value]

        final_complexes = []
        for sp_complex in value:
            # If item is a Complex, add it to the final list
            if isinstance(sp_complex, Complex):
                final_complexes.append(sp_complex)
            # If item is a dict (e.g. from JSON deserialization), construct the model
            elif isinstance(sp_complex, dict):
                try:
                    final_complexes.append(Complex(**sp_complex))
                except Exception as e:
                    raise ValueError(f"Invalid complex dictionary: {e}") from e
            # If item is a string, treat it as a single-chain complex
            elif isinstance(sp_complex, str):
                final_complexes.append(Complex(chains=[sp_complex]))  # type: ignore[list-item]
            # If item is a list that contains strings, treat it as a multi-chain complex
            elif isinstance(sp_complex, list) and all(isinstance(x, str) for x in sp_complex):
                final_complexes.append(Complex(chains=sp_complex))
            else:
                raise ValueError(
                    f"Unsupported input format for auto-normalizing complexes: {sp_complex}. "
                    "Expected type: Complex, dict, str, or list of strings"
                )

        # VALIDATION ==========================================================
        # Validate entity types are supported by this tool
        for comp_idx, comp in enumerate(final_complexes):
            # Re-scope auto-inferred chains to this tool's supported types; explicit types are left as-is.
            # Copy rather than mutate so a caller-supplied Complex reused across tools is never aliased.
            rescoped_chains: list[Chain | Fragment] = []
            rescoped_any = False
            for chain in comp.chains:
                resolved = chain
                if (
                    isinstance(chain, Chain)
                    and chain.entity_type_inferred
                    and chain.entity_type not in cls.SUPPORTED_ENTITY_TYPES
                ):
                    rescoped = detect_sequence_type(chain.sequence, allowed_types=cls.SUPPORTED_ENTITY_TYPES)
                    if rescoped in cls.SUPPORTED_ENTITY_TYPES:
                        resolved = chain.model_copy(update={"entity_type": rescoped})
                        rescoped_any = True
                rescoped_chains.append(resolved)
            if rescoped_any:
                comp_checked = comp.model_copy(update={"chains": rescoped_chains})
                final_complexes[comp_idx] = comp_checked
            else:
                comp_checked = comp

            entity_types = comp_checked.get_entity_type_set()
            unsupported = entity_types - cls.SUPPORTED_ENTITY_TYPES

            if unsupported:
                raise ValueError(
                    f"Complex {comp_idx} contains unsupported entity types: "
                    f"{', '.join(sorted(unsupported))}. "
                    f"{cls.__name__} only supports: "
                    f"{', '.join(sorted(cls.SUPPORTED_ENTITY_TYPES))}"
                )

            if not cls.ALLOWS_CHAIN_MODIFICATIONS and comp_checked.has_modifications():
                raise ValueError(
                    f"Complex {comp_idx} contains modifications. {cls.__name__} does not allow chain modifications; "
                    "call clear_all_modifications() on the complex to predict its unmodified sequence."
                )

        return final_complexes

    def __len__(self) -> int:
        """Get the number of complexes."""
        return len(self.complexes)

    def __getitem__(self, index: int) -> Complex:
        """Get a complex by index."""
        return self.complexes[index]

    def __iter__(self) -> Iterator[Complex]:  # type: ignore[override]
        """Iterate over the complexes."""
        return iter(self.complexes)

    def __repr__(self) -> str:
        """Get a string representation of the complexes."""
        return self.__str__()

    def __str__(self) -> str:
        """Get a string representation of the complexes."""
        return f"StructurePredictionInput(complexes={self.complexes})"

    def get_entity_type_set(self) -> set[str]:
        """Get the set of unique entity types in the input across all complexes."""
        entity_type_set = set()
        for cmplx in self.complexes:
            entity_type_set.update(cmplx.get_entity_type_set())
        return entity_type_set


class StructurePredictionConfig(BaseConfig):
    """Base configuration for structure prediction models.

    Structure prediction tools inherit these shared settings and add
    model-specific parameters.

    Attributes:
        device (str): Device to run the model on. Options include ``"cuda"`` (NVIDIA GPU),
            ``"cpu"`` (CPU execution), or specific GPU devices like ``"cuda:0"``.
            Structure prediction is computationally intensive and strongly benefits
            from GPU acceleration. Default: ``"cuda"``.
        include_pae_matrix (bool): If True, attach the full per-residue PAE
            matrix. Off by default — the matrix is ``O(n_residues^2)`` floats
            and adds noticeable serialization cost. Default: ``False``.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run the model on (e.g., 'cuda', 'cpu')",
        include_in_key=False,
    )
    include_pae_matrix: bool = ConfigField(
        title="Include PAE Matrix",
        default=False,
        description="Attach the full per-residue PAE matrix.",
    )


class MSAStructurePredictionConfig(StructurePredictionConfig):
    """Configuration for structure prediction models that support MSA-based inference.

    Extends ``StructurePredictionConfig`` with optional MSA generation via MMseqs2
    homology search. Tools that support MSA preprocessing should inherit from this class.

    Attributes:
        use_msa (bool): Whether to generate Multiple Sequence Alignments (MSAs) for
            protein chains using MMseqs2 homology search. If ``False``, runs in
            single-sequence mode, unless MSAs are supplied on the input: supplied MSAs
            are always used and override ``use_msa=False``. Default: ``True``.

        msa_search_config (Mmseqs2HomologySearchConfig | None): Configuration for
            MMseqs2 homology search (MSA generation). Only used when ``use_msa=True``.
            Default: Uses Mmseqs2HomologySearchConfig defaults.
        pair_heterocomplex_msas (bool): Whether heterocomplex protein chains
            should be submitted as taxonomy-paired MSA groups. If ``False``,
            every unique protein sequence is searched independently and assigned
            as an unpaired per-chain MSA. Default: ``True``.
    """

    use_msa: bool = ConfigField(
        title="Use MSA",
        default=True,
        description="Whether to auto-generate MSAs via MMseqs2 homology search; supplied MSAs are always used",
    )
    msa_search_config: Mmseqs2HomologySearchConfig | None = ConfigField(
        title="MSA Search Config",
        default=None,
        description="Nested MMseqs2 homology-search config for MSA generation; None uses default settings.",
    )
    pair_heterocomplex_msas: bool = ConfigField(
        title="Pair Heterocomplex MSAs",
        default=True,
        description="Whether heterocomplex protein chains should use taxonomy-paired MSA generation.",
    )

    @classmethod
    def minimal(cls, **kwargs: Any) -> "MSAStructurePredictionConfig":
        """Create a minimal-cost config with MSA generation disabled.

        Args:
            **kwargs (Any): Field values passed to the config constructor.

        Returns:
            MSAStructurePredictionConfig: Config with ``use_msa=False``.
        """
        kwargs.setdefault("use_msa", False)
        return super().minimal(**kwargs)  # type: ignore[return-value]

    def for_hosted_env(self) -> "MSAStructurePredictionConfig":
        """Force the MSA search onto the remote API when this process hosts the tool.

        A local search reads a provisioned database — ``uniref30-2302`` is hundreds of gigabytes —
        which a hosted environment cannot stage on demand, and a deployment rules a tool needing a
        staged corpus out of scope outright. The remote API needs no database and no GPU, so it is
        the only search a hosted process can actually run.

        The substitution is real and worth knowing about: a different database gives a different
        MSA depth and therefore a different structure, so a hosted result will not match one
        produced locally against the user's own database.

        Returns:
            MSAStructurePredictionConfig: This config, or a copy searching remotely.
        """
        remote = hosted_msa_search_config(type(self).__name__, self.msa_search_config)
        return self if remote is None else self.model_copy(update={"msa_search_config": remote})

    def preprocess_offload_reason(self, inputs: StructurePredictionInput) -> str | None:  # type: ignore[override]
        """Name the remote MSA search a hosted run would wait on, or ``None`` when it runs none.

        Mirrors :meth:`preprocess`: supplied MSAs, ``use_msa=False`` and protein-free inputs search
        nothing. A hosted search is always remote (:meth:`for_hosted_env`).

        Args:
            inputs (StructurePredictionInput): Complexes and optional pre-computed MSAs.

        Returns:
            str | None: Why preprocessing is worth running off the GPU, or ``None``.
        """
        if inputs.msas is not None or not self.use_msa or not has_protein_chain(inputs):
            return None
        return "remote MSA search"

    def preprocess(  # type: ignore[override]
        self, inputs: StructurePredictionInput
    ) -> StructurePredictionInput | tuple[StructurePredictionInput, "MSAStructurePredictionConfig"]:
        """Preprocess structure prediction inputs before execution.

        Pre-supplied MSAs are always honored: they skip the MMseqs2 search and force
        ``use_msa=True`` so the model consumes them. Supplying MSAs is an explicit
        request to use them, so it overrides ``use_msa=False`` (which otherwise folds
        single-sequence); without this, predictors that gate model-level MSA usage on
        ``use_msa`` (e.g. Protenix) would silently ignore the supplied alignments.

        Args:
            inputs (StructurePredictionInput): Complexes and optional pre-computed MSAs.

        Returns:
            StructurePredictionInput | tuple[StructurePredictionInput, MSAStructurePredictionConfig]:
                Inputs with MSAs populated, paired with a use_msa-enabled config when MSAs were supplied.
        """
        # Pre-supplied MSAs bypass the search and its query-row remap; validate their chain
        # keying so every predictor catches mis-keyed MSAs uniformly, then return a config
        # with use_msa=True so the model actually consumes them. Returned as a copy, never
        # assigned: mutating self would carry use_msa=True into the caller's later calls.
        if inputs.msas is not None:
            _validate_complex_msas_match_chains(inputs.complexes, inputs.msas)
            return inputs, self.model_copy(update={"use_msa": True})
        if not self.use_msa:
            return inputs
        return _preprocess_structure_prediction_msas(
            inputs,
            self.msa_search_config,
            self.verbose,
            pair_heterocomplex_msas=self.pair_heterocomplex_msas,
            client_identity=self._client_identity,
        )


class StructurePredictionOutput(BaseToolOutput):
    """Output from structure prediction models.

    Contains predicted 3D structures for one or more input complexes.

    Attributes:
        structures (list[Structure]): List of predicted structures, one per
            input complex. Each structure contains the 3D coordinates in PDB or CIF
            format along with model-specific confidence metrics. The order matches the
            input complexes order.

    Note:
        Supports list-like operations to access individual
        structures: indexing (``output[0]``), iteration (``for struct in output``),
        and length (``len(output)``).
    """

    structures: list[Structure] = Field(
        title="Structures",
        description="List of predicted structures, one per input complex.",
    )

    def __len__(self) -> int:
        """Get the number of predicted structures."""
        return len(self.structures)

    def __getitem__(self, index: int) -> Structure:
        """Get a predicted structure by index."""
        return self.structures[index]

    def __iter__(self) -> Iterator[Structure]:  # type: ignore[override]
        """Iterate over the predicted structures."""
        return iter(self.structures)

    def __repr__(self) -> str:
        """Get a string representation of the predicted structures."""
        return self.__str__()

    def __str__(self) -> str:
        """Get a string representation of the predicted structures."""
        return f"StructurePredictionOutput(structures={self.structures})"

    # ===============================
    # Export Options
    # ===============================
    @property
    def output_format_options(self) -> list[str]:
        """List of valid file formats for exporting the tool output."""
        return ["cif", "pdb"]

    @property
    def output_format_default(self) -> str:
        """Default file format for exporting the tool output."""
        return "pdb"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Export the tool output to a file or directory of files."""
        path = Path(export_path)
        path.mkdir(parents=True, exist_ok=True)
        for structure_idx, structure in enumerate(self.structures):
            if file_format == "pdb":
                structure.write_pdb(path / f"structure_{structure_idx}.pdb")
            elif file_format == "cif":
                structure.write_cif(path / f"structure_{structure_idx}.cif")
            else:
                raise ValueError(f"Invalid file format: {file_format}")


# ============================================================================
# Shared preprocessing
# ============================================================================
def _validate_complex_msas_match_chains(complexes: list[Complex], msas: list[ComplexMSAs]) -> None:
    """Validate that each pre-supplied MSA's query row matches its chain.

    Pre-supplied MSAs (``StructurePredictionInput.msas``) bypass ColabFold search and
    its query-row remap, so a mis-keyed MSA would be folded onto the wrong chain. Each
    ``per_chain[ch_idx]`` and ``unpaired_per_chain[ch_idx]`` must reference a protein chain at
    ``complexes[i].chains[ch_idx]`` and carry that chain's sequence as its first (query) row.

    Args:
        complexes (list[Complex]): Complexes the MSAs were supplied for.
        msas (list[ComplexMSAs]): Per-complex MSA bundles, parallel to ``complexes``.

    Raises:
        ValueError: If lengths differ, a chain index is out of range or non-protein,
            or an MSA query row does not match its chain sequence.
    """
    if len(msas) != len(complexes):
        raise ValueError(f"Pre-supplied msas length ({len(msas)}) does not match complexes length ({len(complexes)}).")
    for comp_idx, (comp, complex_msas) in enumerate(zip(complexes, msas, strict=True)):
        keyed = [*complex_msas.per_chain.items(), *(complex_msas.unpaired_per_chain or {}).items()]
        for ch_idx, msa in keyed:
            if ch_idx >= len(comp.chains):
                raise ValueError(
                    f"Pre-supplied MSA for complex {comp_idx} references chain index {ch_idx}, "
                    f"but the complex has only {len(comp.chains)} chain(s)."
                )
            chain = comp.chains[ch_idx]
            if not isinstance(chain, Chain) or chain.entity_type != "protein":
                raise ValueError(
                    f"Pre-supplied MSA for complex {comp_idx} chain {ch_idx} is keyed to a "
                    "non-protein chain; MSAs are only valid for protein chains."
                )
            query_sequence = msa.original_sequences[0]
            if query_sequence != chain.sequence:
                raise ValueError(
                    f"Pre-supplied MSA for complex {comp_idx} chain {ch_idx} has query row "
                    f"{format_sequence_for_error(query_sequence)!r}, expected "
                    f"{format_sequence_for_error(chain.sequence)!r}. Per-chain MSAs must be keyed "
                    "by Complex chain index with the chain's sequence in the first row."
                )


def hosted_msa_search_config(owner: str, msa_search_config: Any) -> Any:
    """Return a remote-mode copy of a local MSA search config, or ``None`` when no change is needed.

    Shared by every config that searches MSAs, so each forces a hosted search remote the same way.

    Args:
        owner (str): Name of the config asking, for the warning.
        msa_search_config (Any): The nested ``Mmseqs2HomologySearchConfig``, or ``None``.

    Returns:
        Any: A copy with ``search_mode="remote"``, or ``None`` when the search is already remote.
    """
    if msa_search_config is None or msa_search_config.search_mode == "remote":
        return None
    logger.warning(
        "%s: searching MSAs remotely instead of against %r. A hosted environment cannot stage "
        "a local database, so results will differ from a local search.",
        owner,
        msa_search_config.dataset,
    )
    return msa_search_config.model_copy(update={"search_mode": "remote"})


def has_protein_chain(inputs: StructurePredictionInput) -> bool:
    """Return True when any complex has a protein chain, the only chains an MSA search covers."""
    return any(
        isinstance(chain, Chain) and chain.entity_type == "protein"
        for comp in inputs.complexes
        for chain in comp.chains
    )


def _preprocess_structure_prediction_msas(
    inputs: StructurePredictionInput,
    msa_search_config: Any,
    verbose: int = 0,
    *,
    pair_heterocomplex_msas: bool = True,
    client_identity: str | None = None,
) -> StructurePredictionInput:
    """Generate per-complex MSAs and attach them as ``list[ComplexMSAs]``.

    Heterocomplex protein chains within the same complex are submitted as one
    taxonomy-paired query so the model can exploit cross-chain co-evolutionary
    signal. Single-chain and homo-multimer complexes use the unpaired path with
    cross-complex sequence deduplication.

    Args:
        inputs (StructurePredictionInput): Structure prediction input containing complexes.
        msa_search_config (Any): MMseqs2 homology-search configuration.
        verbose (int): Verbosity level (truthy = log progress); see :class:`BaseConfig`.
        pair_heterocomplex_msas (bool): If ``True``, heterocomplex protein chains
            are submitted as taxonomy-paired groups. If ``False``, all protein
            chains use independent unpaired MSAs, deduplicated by sequence.
        client_identity (str | None): Who asked, from the predictor's config. The search sends it
            to the MSA server, and reads it from its own config, which never carries it otherwise.

    Returns:
        StructurePredictionInput: Updated inputs with ``msas`` set to a list of
            ``ComplexMSAs`` parallel to ``complexes``; ``paired=True`` for
            heterocomplexes whose chains share taxonomy.
    """
    if inputs.msas is not None:
        if len(inputs.msas) != len(inputs.complexes):
            raise ValueError(
                f"Pre-supplied msas length ({len(inputs.msas)}) does not match "
                f"complexes length ({len(inputs.complexes)})."
            )
        if verbose:
            total = sum(len(cm.per_chain) for cm in inputs.msas)
            logger.info(f"Using {total} pre-supplied chain MSA(s), skipping MSA search")
        return inputs

    from proto_tools.tools.sequence_alignment.mmseqs2.homology_search import (
        Mmseqs2HomologySearchConfig,
        Mmseqs2HomologySearchInput,
        run_mmseqs2_homology_search,
    )

    # Predictor configs default msa_search_config to None, meaning the search tool's defaults.
    msa_search_config = msa_search_config or Mmseqs2HomologySearchConfig()
    if client_identity and msa_search_config._client_identity is None:
        msa_search_config = msa_search_config.model_copy()
        msa_search_config._client_identity = client_identity

    # Build query groups + per-complex reassembly plan: heterocomplex chains → one paired group;
    # single-chain / homo-multimer → unpaired queries deduped by sequence. Every query carries a
    # globally-unique sequence_id (`u{idx}` singletons, `p{group}_{chain}` paired) since shared chains
    # can recur across groups and sequence-hash auto-ids would reject them as duplicates.
    queries_input: list[tuple[str, str] | list[tuple[str, str]]] = []
    unpaired_seq_to_query_idx: dict[str, int] = {}
    # Per complex: (protein chains as (chain_idx, sequence), paired group index or None).
    complex_plans: list[tuple[list[tuple[int, str]], int | None]] = []

    for comp in inputs.complexes:
        protein_chains: list[tuple[int, str]] = [
            (ci, ch.sequence)
            for ci, ch in enumerate(comp.chains)
            if isinstance(ch, Chain) and ch.entity_type == "protein"
        ]
        if not protein_chains:
            complex_plans.append(([], None))
            continue

        unique_seqs_in_complex = {seq for _, seq in protein_chains}
        if not pair_heterocomplex_msas or len(unique_seqs_in_complex) == 1:
            for _ch_idx, seq in protein_chains:
                if seq not in unpaired_seq_to_query_idx:
                    idx = len(queries_input)
                    unpaired_seq_to_query_idx[seq] = idx
                    queries_input.append((seq, f"u{idx}"))
            complex_plans.append((protein_chains, None))
        else:
            group_idx = len(queries_input)
            queries_input.append([(seq, f"p{group_idx}_{c}") for c, (_, seq) in enumerate(protein_chains)])
            complex_plans.append((protein_chains, group_idx))

    if not queries_input:
        return inputs

    search_source: MSASearchSource = (
        "colabfold_server" if msa_search_config.search_mode == "remote" else "local_mmseqs2"
    )

    if verbose:
        n_paired = sum(1 for _, qi in complex_plans if qi is not None)
        logger.info(
            f"Generating MSAs: {len(unpaired_seq_to_query_idx)} unpaired sequence(s), "
            f"{n_paired} paired group(s) for heterocomplexes..."
        )

    # queries accepts (sequence, id) tuples and lists thereof; the field validator coerces them.
    search_output = run_mmseqs2_homology_search(
        Mmseqs2HomologySearchInput(queries=queries_input),  # type: ignore[arg-type]
        msa_search_config,
    )

    if search_output.success is False:
        errors = search_output.errors or ["unknown error"]
        raise RuntimeError(f"mmseqs2-homology-search MSA generation failed: {' | '.join(errors)}")

    # Results are parallel to queries_input; each result's per-chain lists are parallel to its chains.
    results = search_output.results
    seq_to_msa: dict[str, MSA] = {}
    for seq, query_idx in unpaired_seq_to_query_idx.items():
        msa = results[query_idx].msas[0]  # unpaired query → single-chain result
        if msa is not None:
            seq_to_msa[seq] = msa

    # Reassemble one bundle per complex. Keep an explicit empty bundle when a
    # completed search found no homologs: dropping it would erase the difference
    # between "not requested" and "requested with no hits" before dispatch.
    msas_list: list[ComplexMSAs] = []
    for protein_chains, paired_query_idx in complex_plans:
        per_chain: dict[int, MSA] = {}
        requested_chain_indices = [chain_idx for chain_idx, _sequence in protein_chains]
        if paired_query_idx is not None:
            paired_result = results[paired_query_idx]
            # Prefer the row-aligned paired MSAs; fall back to the unpaired set (paired=False)
            # when the chains shared no taxonomy and pairing produced nothing.
            unpaired_per_chain: dict[int, MSA] | None = None
            if any(m is not None for m in paired_result.paired_msas):
                chain_msas, paired = paired_result.paired_msas, True
                # The same search already produced each chain's deep unpaired MSA; retain it
                # (as unpaired_per_chain) so predictors can use full per-chain depth alongside
                # the paired rows, instead of discarding it.
                if any(m is not None for m in paired_result.msas):
                    unpaired_per_chain = {
                        ch_idx: umsa
                        for (ch_idx, _seq), umsa in zip(protein_chains, paired_result.msas, strict=True)
                        if umsa is not None
                    } or None
            else:
                chain_msas, paired = paired_result.msas, False
            for (ch_idx, _seq), msa in zip(protein_chains, chain_msas, strict=True):
                if msa is not None:
                    per_chain[ch_idx] = msa
            msas_list.append(
                ComplexMSAs(
                    per_chain=per_chain,
                    paired=paired,
                    unpaired_per_chain=unpaired_per_chain,
                    source=search_source,
                    requested_chain_indices=requested_chain_indices,
                )
            )
        else:
            for ch_idx, seq in protein_chains:
                msa = seq_to_msa.get(seq)
                if msa is not None:
                    per_chain[ch_idx] = msa
            msas_list.append(
                ComplexMSAs(
                    per_chain=per_chain,
                    paired=False,
                    source=search_source,
                    requested_chain_indices=requested_chain_indices,
                )
            )

    return inputs.model_copy(update={"msas": msas_list})


_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _row_to_base36_5(n: int) -> str:
    """5-char uppercase base36 of n, zero-padded. Covers 36**5 ≈ 60M rows."""
    out = []
    while n > 0:
        n, r = divmod(n, 36)
        out.append(_BASE36[r])
    return "".join(reversed(out)).rjust(5, "0")


def write_paired_a3m_with_uniprot_headers(msa: MSA, paired_a3m_path: str) -> None:
    r"""Write A3M with UniProt-format headers so species-id-based predictors engage cross-chain pairing.

    AlphaFold3 and Protenix pair MSA rows by extracting a species token from each
    sequence header via regex ``(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|[A-Z0-9]{1,10}_[A-Z0-9]{1,5}``;
    rows whose species appears in ≥2 chains become paired rows. Raw ColabFold
    ``pair.a3m`` headers (``UniRef100_*``) do not match the regex, so we
    synthesize ``>tr|PAIR{B36}|P_{B36}`` for each non-query row where
    ``{B36}`` is the 5-char base36 encoding of the row index. Identical B36
    across chains for matching rows engages pairing by row position (which is
    how ColabFold's paired output is already aligned by taxonomy upstream).
    The query row keeps an inert ``>query`` header; both predictors special-case
    row 0 as the query regardless.
    """
    sequences = msa.aligned_sequences
    lines = [">query", sequences[0]]
    for row_idx, seq in enumerate(sequences[1:], start=1):
        token = _row_to_base36_5(row_idx)
        lines.append(f">tr|PAIR{token}|P_{token}")
        lines.append(seq)
    with open(paired_a3m_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_query_only_a3m(sequence: str, a3m_path: str) -> None:
    """Write an explicit one-row A3M for a completed search with no homolog hits.

    The ordinary :class:`MSA` entity intentionally requires at least two rows,
    while several predictor input formats accept a query-only A3M to suppress
    their own implicit remote search.

    Args:
        sequence (str): Ungapped protein query sequence.
        a3m_path (str): Destination path for the query-only A3M.
    """
    with open(a3m_path, "w") as f:
        f.write(f">query\n{sequence}\n")


def resolve_chain_ids(chains: Sequence[Chain | Fragment]) -> list[str]:
    """Per-chain IDs in order: explicit ``chain.id`` when set, else ``chain_label(i)``.

    The single source of truth for the chain IDs predictors send to their worker
    and select on, guaranteeing each is unique. A ligand whose id collides with
    another chain — e.g. ``Complex.from_structure`` keys a bound ligand to its
    polymer's chain id — is reassigned the next free positional label that no
    other chain claims. Duplicate *polymer* ids are a caller error and raise.
    """
    preferred = [chain.id or chain_label(idx) for idx, chain in enumerate(chains)]
    reserved = set(preferred)  # every id some chain wants; never hand these out as a fallback
    used: set[str] = set()
    ids: list[str] = []
    for chain, preferred_id in zip(chains, preferred, strict=True):
        cid = preferred_id
        if cid in used:
            if chain.entity_type != "ligand":
                raise ValueError(
                    f"complex has duplicate chain ID {cid!r} (an explicit 'id' collides with another "
                    "chain's id or positional A/B/... label); give each chain a distinct 'id'."
                )
            free = 0
            while chain_label(free) in reserved or chain_label(free) in used:
                free += 1
            cid = chain_label(free)
        used.add(cid)
        ids.append(cid)
    return ids


def align_with_input(
    structure: Structure,
    chains: Sequence[Chain | Fragment],
    *,
    complex_msas: ComplexMSAs | None = None,
    report_msa: bool = False,
    msa_sent: "Mapping[int, SentMSA] | None" = None,
    msa_subsampling: MSASubsampling | None = None,
) -> Structure:
    """Align a predicted structure's chains with the complex it was predicted from.

    Each output chain is matched to the input chain it came from, renamed to that chain's ID,
    and typed from its ``entity_type`` with :meth:`Structure.with_chain_types`. The input is
    the source of truth for chain types, because predictors' writers misstate them: ESMFold2's
    mmCIF declares an amino-acid ligand a one-residue polymer, and RF3 writes its ligands as ATOM
    residues with no entity records.

    Chains are matched by ID when the output IDs are those of ``resolve_chain_ids(chains)``.
    Otherwise they are matched by position, which assumes the predictor kept the input order,
    so each pairing is checked first: an output chain matched to a polymer must hold as many
    residues as that polymer's sequence. A completed prediction is never discarded: when the
    chain counts differ, a positional pairing fails that check (a predictor that renamed the
    chains and also dropped a terminal residue, say), the chains cannot be renamed, or a chain
    sent as one polymer type reads as another, the structure is returned as written, with the
    predictor's own chain IDs and a warning, and the parser's own typing applies.

    When ``report_msa`` is true, attach the MSA conditioning report built from ``complex_msas``
    and ``msa_sent``, the writer's per-chain record of the rows it sent the backend.
    """
    expected_ids = resolve_chain_ids(chains)
    observed_ids = [chain.name for chain in structure.gemmi_struct[0]]
    # Every input chain has an entity type by now: Chain infers it when not given, Fragment is always a ligand.
    types = {cid: chain.entity_type for chain, cid in zip(chains, expected_ids, strict=True) if chain.entity_type}
    normalized = structure
    problem = None
    try:
        if sorted(observed_ids) == sorted(expected_ids):
            matched = structure
        elif len(observed_ids) == len(expected_ids):
            matched = structure.with_renamed_chains(dict(zip(observed_ids, expected_ids, strict=True)))
            problem = _positional_mismatch(matched, chains, expected_ids)
        else:
            problem = f"it returned {len(observed_ids)} chain(s) for {len(expected_ids)} input chain(s)"
        if problem is None:
            normalized = matched.with_chain_types(types)
    except ValueError as exc:
        problem = str(exc)
    if problem is not None:
        logger.warning(
            "%s: not typing chains from the input because %s; chain IDs and types are left as written.",
            structure.source or "structure prediction",
            problem,
        )

    if report_msa:
        from proto_tools.tools.structure_prediction.msa_reporting import (
            build_msa_conditioning,
            describe_msa_conditioning,
        )

        normalized.msa_conditioning = build_msa_conditioning(
            chains, complex_msas, msa_sent or {}, subsampling=msa_subsampling, tool=structure.source
        )
        logger.debug("%s MSA sent: %s", structure.source, describe_msa_conditioning(normalized.msa_conditioning))
    return normalized


def _positional_mismatch(structure: Structure, chains: Sequence[Chain | Fragment], ids: list[str]) -> str | None:
    """Return why a by-position pairing of output and input chains is wrong, or ``None`` if it holds.

    An output chain paired with an input polymer must hold as many residues as the polymer's
    sequence. Two chains swapped by a predictor that also renamed them would fail this for at
    least one polymer, so a protein is never typed as a ligand, or the reverse, by mistake.

    Args:
        structure (Structure): The prediction, its chains already renamed to ``ids`` by position.
        chains (Sequence[Chain | Fragment]): The input chains, in order.
        ids (list[str]): The input chain IDs, ``resolve_chain_ids(chains)``.

    Returns:
        str | None: A description of the first mismatched pairing, or ``None``.
    """
    residues = {chain.name: len(chain) for chain in structure.gemmi_struct[0]}
    for chain, cid in zip(chains, ids, strict=True):
        if isinstance(chain, Chain) and chain.entity_type != "ligand" and residues[cid] != len(chain.sequence):
            return (
                f"by position, output chain {cid!r} has {residues[cid]} residue(s) but input {chain.entity_type} "
                f"chain {cid!r} has {len(chain.sequence)}"
            )
    return None


# ============================================================================
# AF3-style token counting
# ============================================================================
def count_structure_tokens(chains: list[Chain | Fragment]) -> int:
    """Count tokens for a complex under AlphaFold3-style tokenization.

    1 token per amino acid / nucleotide; heavy-atom count per ligand Fragment and
    per modified residue (from the free CCD component — exact for Protenix, a safe
    +1 over-estimate for Chai-1). Shared by the AF3-family predictors that enforce a
    token budget; callers tokenize any tool-specific entity types (e.g. Chai-1
    glycans) themselves.

    Args:
        chains (list[Chain | Fragment]): Chains in the complex.

    Returns:
        int: Total token count.

    Raises:
        ValueError: If a modification CCD code cannot be resolved.
    """
    total = 0
    for chain in chains:
        if isinstance(chain, Fragment):
            total += chain.heavy_atom_count
            continue
        # Dedupe by position so the residue-token removal and heavy-atom addition stay consistent.
        mods_by_position = {mod.position: mod.modification_code for mod in chain.modifications}
        standard_count = len(chain.sequence) - len(mods_by_position)
        modified_token_count = sum(count_heavy_atoms_for_ccd(code) for code in mods_by_position.values())
        total += standard_count + modified_token_count
    return total
