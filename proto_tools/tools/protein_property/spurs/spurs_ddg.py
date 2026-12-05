"""SPURS single-mutation stability change (ΔΔG) prediction from a protein structure."""

import csv
import logging
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from proto_tools.entities.structures import Structure
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseConfig,
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    InputField,
    ToolInstance,
)
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.progress import progress_bar

logger = logging.getLogger(__name__)

# Bundled checkpoint names auto-downloaded by setup.sh; any other model_checkpoint value is a user path.
_BUNDLED_MODELS: frozenset[str] = frozenset({"spurs"})

_EXAMPLE_PDB = Path(__file__).parents[2] / "inverse_folding" / "example_input_fixture.pdb"


# ============================================================================
# Data Models
# ============================================================================
class SPURSDdgInput(BaseToolInput):
    """Input for SPURS ΔΔG prediction.

    Attributes:
        structures (list[Structure]): Protein structures, each given as PDB/CIF content or a file
            path (a predicted structure, e.g. from ``esmfold-prediction``, works). Every single
            mutant of the configured chain is scored. A single structure is normalized to a list.
    """

    structures: list[Structure] = InputField(
        title="Structures",
        description="Protein structures (PDB/CIF text or path); every single mutant of one chain is scored",
    )

    @field_validator("structures", mode="before")
    @classmethod
    def normalize_structures(cls, value: Any) -> Any:
        """Accept a single structure (object, content string or path) as a one-element list."""
        if isinstance(value, (str, Path, Structure)):
            return [value]
        return value

    @field_validator("structures")
    @classmethod
    def validate_structures(cls, structures: list[Structure]) -> list[Structure]:
        """Reject an empty list."""
        if not structures:
            raise ValueError("structures must contain at least one structure")
        return structures


class SPURSDdgConfig(BaseConfig):
    """Configuration for SPURS ΔΔG prediction.

    Attributes:
        chain_id (str | None): Chain to mutate. ``None`` takes the first protein chain. SPURS reads
            only this chain, so other chains do not contribute structural context, as in upstream
            ``spurs.inference.parse_pdb``.
        model_checkpoint (str): Bundled checkpoint name (``"spurs"``, the published single-mutant
            model trained on the Megascale training split) or a path to a custom SPURS run
            directory holding ``.hydra/config.yaml`` and ``checkpoints/best.ckpt``.
        device (str): Device for inference.
    """

    device: str = ConfigField(
        title="Device",
        default="cuda",
        description="Device to run SPURS inference on",
        include_in_key=False,
    )
    chain_id: str | None = ConfigField(
        title="Chain ID",
        default=None,
        description="Chain to mutate (one character); None takes the first protein chain",
    )
    model_checkpoint: str = ConfigField(
        title="Model / Checkpoint",
        default="spurs",
        description="Bundled checkpoint name ('spurs') or a path to a custom SPURS run directory",
        reload_on_change=True,
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A custom checkpoint directory exists only on this machine, so no remote worker can read it."""
        if self.model_checkpoint not in _BUNDLED_MODELS:
            return (
                "model_checkpoint points to a local directory. "
                f"Use a bundled checkpoint name ({', '.join(sorted(_BUNDLED_MODELS))}), or run locally with "
                "device='cuda' or device='cpu'."
            )
        return None


class SPURSMutation(BaseModel):
    """Predicted stability change of one single-residue substitution.

    Attributes:
        mutation (str): Substitution label ``{wildtype}{residue_number}{mutant}`` in the structure's
            own residue numbering, e.g. ``"S96A"``.
        residue_number (str): Author residue number of the mutated residue, with its insertion
            code if any.
        sequence_index (int): 1-indexed position in ``SPURSResult.sequence``.
        wildtype (str): Wild-type residue (one-letter code).
        mutant (str): Substituted residue (one-letter code).
        ddg (float): Predicted ΔΔG in kcal/mol, ΔG(mutant) - ΔG(wild type) of folding free energy
            in SPURS's convention: **negative values are stabilizing**, positive destabilizing.
    """

    model_config = ConfigDict(extra="forbid")

    mutation: str = Field(title="Mutation", description="Substitution label, e.g. S96A, in structure numbering")
    residue_number: str = Field(title="Residue Number", description="Author residue number plus insertion code")
    sequence_index: int = Field(title="Sequence Index", description="1-indexed position in the chain's sequence")
    wildtype: str = Field(title="Wild Type", description="Wild-type residue (one-letter code)")
    mutant: str = Field(title="Mutant", description="Substituted residue (one-letter code)")
    ddg: float = Field(title="ΔΔG", description="Predicted ΔΔG in kcal/mol; negative is stabilizing")


class SPURSResult(BaseModel):
    """Site-saturation ΔΔG predictions for one structure.

    Attributes:
        chain_id (str): Chain that was mutated.
        sequence (str): Wild-type sequence of that chain as SPURS read it.
        mutations (list[SPURSMutation]): All 19 substitutions at every position of ``sequence``,
            position-major in the order ``ACDEFGHIKLMNPQRSTVWY``.
    """

    model_config = ConfigDict(extra="forbid")

    chain_id: str = Field(title="Chain ID", description="Chain that was mutated")
    sequence: str = Field(title="Sequence", description="Wild-type sequence of the chain as SPURS read it")
    mutations: list[SPURSMutation] = Field(
        title="Mutations", description="Predicted ΔΔG for all 19 substitutions at every position"
    )


class SPURSDdgOutput(BaseToolOutput):
    """Output from SPURS ΔΔG prediction.

    Attributes:
        results (list[SPURSResult]): One site-saturation scan per input structure, in input order.
    """

    results: list[SPURSResult] = Field(
        default_factory=list,
        title="Results",
        description="One site-saturation ΔΔG scan per input structure, in input order",
    )

    @property
    def output_format_options(self) -> list[str]:
        """Supported export formats."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export format."""
        return "csv"

    def _export_output(self, export_path: str | os.PathLike, file_format: str) -> None:  # type: ignore[type-arg]
        """Write one row per (structure, mutation) to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Unsupported format: {file_format}")
        columns = ["structure_index", "chain_id", "mutation", "residue_number", "sequence_index", "wildtype", "mutant"]
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([*columns, "ddg"])
            for index, result in enumerate(self.results):
                for m in result.mutations:
                    writer.writerow(
                        [
                            index,
                            result.chain_id,
                            m.mutation,
                            m.residue_number,
                            m.sequence_index,
                            m.wildtype,
                            m.mutant,
                            m.ddg,
                        ]
                    )


def resolve_chain_id(structure: Structure, chain_id: str | None) -> str:
    """Return the chain to mutate: ``chain_id`` if given, else the structure's first protein chain.

    Args:
        structure (Structure): Input structure.
        chain_id (str | None): Requested chain, or ``None`` for the first protein chain.

    Returns:
        str: A one-character chain ID present in ``structure``.
    """
    chain_types = structure.get_chain_types()
    if chain_id is None:
        proteins = [cid for cid, kind in chain_types.items() if kind == "protein"]
        if not proteins:
            raise ValueError(f"structure has no protein chain (chains: {chain_types})")
        chain_id = proteins[0]
    elif chain_id not in chain_types:
        raise ValueError(f"chain {chain_id!r} not in structure (chains: {sorted(chain_types)})")
    if len(chain_id) != 1:
        raise ValueError(f"chain {chain_id!r}: SPURS reads PDB-format files, which allow one-character chain IDs")
    return chain_id


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> SPURSDdgInput:
    """Minimal valid input for testing and examples (a 65-residue ESMFold prediction)."""
    return SPURSDdgInput(structures=[Structure.from_file(str(_EXAMPLE_PDB))])


@tool(
    key="spurs-ddg",
    label="SPURS ΔΔG",
    category="protein_property",
    input_class=SPURSDdgInput,
    config_class=SPURSDdgConfig,
    output_class=SPURSDdgOutput,
    description="Predict the stability change (ΔΔG) of every single mutant of a protein structure with SPURS",
    example_input=example_input,
    uses_gpu=True,
    cacheable=True,
    iterable_input_fields=["structures"],
    iterable_output_field="results",
    max_chunk_size=16,
)
def run_spurs_ddg(
    inputs: SPURSDdgInput,
    config: SPURSDdgConfig,
    instance: Any = None,
) -> SPURSDdgOutput:
    """Predict ΔΔG for every single-residue substitution of one chain with SPURS.

    SPURS feeds a ProteinMPNN encoding of the backbone into an ESM2-650M language model through
    a structural adapter, then maps each position's representation to a ΔΔG for each of the 20
    amino acids, reported relative to the wild-type residue (the wild type itself is 0).

    Args:
        inputs (SPURSDdgInput): Structures to scan.
        config (SPURSDdgConfig): Chain, checkpoint and runtime settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        SPURSDdgOutput: One ``SPURSResult`` per input structure, index-aligned with
            ``inputs.structures``. ΔΔG is in kcal/mol and negative values are stabilizing.

    Example:
        >>> out = run_spurs_ddg(SPURSDdgInput(structures="protein.pdb"), SPURSDdgConfig())
        >>> best = min(out.results[0].mutations, key=lambda m: m.ddg)  # most stabilizing
    """
    logger.debug("Using local venv for spurs ddg")
    results = []
    for structure in progress_bar(inputs.structures, desc="SPURS ΔΔG", unit="structure", disable=not config.verbose):
        chain_id = resolve_chain_id(structure, config.chain_id)
        with structure.temp_file() as pdb_path:
            output = ToolInstance.dispatch(
                "spurs",
                {
                    "operation": "ddg",
                    "pdb_path": str(pdb_path),
                    "chain_id": chain_id,
                    "model_checkpoint": config.model_checkpoint,
                    "device": config.device,
                },
                instance=instance,
                config=config,
            )
        results.append(
            SPURSResult(
                chain_id=chain_id,
                sequence=output["sequence"],
                mutations=[SPURSMutation(**row) for row in output["mutations"]],
            )
        )
    return SPURSDdgOutput(
        results=results,
        metadata={"num_structures": len(results), "model_checkpoint": config.model_checkpoint},
    )
