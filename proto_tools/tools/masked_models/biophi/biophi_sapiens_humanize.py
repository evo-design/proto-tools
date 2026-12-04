"""BioPhi Sapiens antibody humanization tool."""

import logging
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, model_validator

from proto_tools.entities.antibody import Antibody
from proto_tools.tools.masked_models.biophi.shared_data_models import BioPhiInput, BioPhiNumberingConfig
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseToolOutput, ConfigField, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# Input:
BioPhiSapiensHumanizeInput = BioPhiInput


class SapiensMutation(BaseModel):
    """One residue Sapiens changed.

    Attributes:
        position (str): Residue position in the configured numbering scheme, e.g. ``H5`` or ``L27A``.
        parental (str): Parental residue.
        humanized (str): Humanized residue.
    """

    position: str = Field(title="Position", description="Position in the configured numbering scheme, e.g. H5.")
    parental: str = Field(title="Parental Residue", description="Residue in the parental chain.")
    humanized: str = Field(title="Humanized Residue", description="Residue in the humanized chain.")


class SapiensChainHumanization(BaseModel):
    """Humanization of one variable-region chain.

    Attributes:
        chain_type (str): ANARCI chain type: ``H`` (heavy), ``K`` (kappa) or ``L`` (lambda).
        parental_sequence (str): The input sequence.
        humanized_sequence (str): The Sapiens-humanized sequence.
        mutations (list[SapiensMutation]): Residues that differ, in sequence order.
    """

    chain_type: str = Field(title="Chain Type", description="ANARCI chain type: H, K or L.")
    parental_sequence: str = Field(title="Parental Sequence", description="The input variable-region sequence.")
    humanized_sequence: str = Field(title="Humanized Sequence", description="The Sapiens-humanized sequence.")
    mutations: list[SapiensMutation] = Field(
        title="Mutations",
        description="Residues that differ between parental and humanized chains.",
    )


class SapiensHumanization(Metrics):
    """Sapiens humanization of one antibody.

    Metrics documented in ``metric_spec``:
        num_mutations (int): Mutations introduced across both chains.

    Attributes:
        heavy_chain (SapiensChainHumanization | None): VH result, or None when no VH was given.
        light_chain (SapiensChainHumanization | None): VL result, or None when no VL was given.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "num_mutations": {
            "description": "Humanizing mutations introduced across both chains.",
            "availability": "always",
            "type": "int",
            "min": 0.0,
            "max": None,
            "unit": None,
            "better_values_are": "context-dependent",
        },
    }

    heavy_chain: SapiensChainHumanization | None = Field(
        default=None, title="Heavy Chain", description="VH humanization, or None when no VH was given."
    )
    light_chain: SapiensChainHumanization | None = Field(
        default=None, title="Light Chain", description="VL humanization, or None when no VL was given."
    )


class BioPhiSapiensHumanizeConfig(BioPhiNumberingConfig):
    """Configuration for Sapiens humanization.

    Each iteration replaces every position with Sapiens' most likely residue and, unless
    ``humanize_cdrs`` is set, grafts the parental CDRs back.

    Attributes:
        scheme (NumberingScheme): ANARCI numbering scheme.
        cdr_definition (CDRDefinition): CDR definition used for grafting.
        iterations (int): Rounds of Sapiens prediction; more rounds find more mutations.
        humanize_cdrs (bool): Allow mutations inside the CDRs too.
        backmutate_vernier (bool): Restore parental Vernier-zone residues after grafting.
    """

    iterations: int = ConfigField(
        default=1,
        ge=0,
        le=10,
        title="Iterations",
        description="Rounds of Sapiens prediction; later rounds find further mutations.",
    )
    humanize_cdrs: bool = ConfigField(
        default=False,
        title="Humanize CDRs",
        description="Allow humanizing mutations inside the CDRs (default keeps parental CDRs).",
    )
    backmutate_vernier: bool = ConfigField(
        default=False,
        title="Back-mutate Vernier",
        description="Restore parental Vernier-zone residues after CDR grafting.",
    )

    @model_validator(mode="after")
    def _reject_vernier_with_cdrs(self) -> "BioPhiSapiensHumanizeConfig":
        """BioPhi refuses Vernier back-mutation when the CDRs are humanized too."""
        if self.humanize_cdrs and self.backmutate_vernier:
            raise ValueError("backmutate_vernier cannot be combined with humanize_cdrs (BioPhi rejects it)")
        return self


class BioPhiSapiensHumanizeOutput(BaseToolOutput):
    """Output from Sapiens humanization.

    Attributes:
        humanizations (list[SapiensHumanization]): One result per input antibody, index-aligned.
    """

    humanizations: list[SapiensHumanization] = Field(
        default_factory=list,
        title="Humanizations",
        description="One humanization per input antibody, index-aligned with the inputs.",
    )

    @property
    def output_format_options(self) -> list[str]:
        """Valid export formats."""
        return ["fasta", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export format."""
        return "fasta"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write the humanized chains as FASTA, or the full result as JSON."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "fasta":
            raise ValueError(f"Invalid file format: {file_format}")
        lines = []
        for index, result in enumerate(self.humanizations):
            for label, chain in (("VH", result.heavy_chain), ("VL", result.light_chain)):
                if chain is not None:
                    lines += [f">antibody_{index}_{label} mutations={len(chain.mutations)}", chain.humanized_sequence]
        path.write_text("\n".join(lines) + "\n")


def example_input() -> BioPhiSapiensHumanizeInput:
    """Minimal valid input for testing and examples."""
    # Mouse anti-lysozyme antibody D1.3 Fv (PDB 1VFB).
    return BioPhiSapiensHumanizeInput(
        antibodies=[
            Antibody(
                heavy_chain="QVQLKESGPGLVAPSQSLSITCTVSGFSLTGYGVNWVRQPPGKGLEWLGMIWGDGNTDYNSALKSRLSISKDNSKSQVFLKMNSLHTDDTARYYCARERDYRLDYWGQGTTLTVSS",
                light_chain="DIQMTQSPASLSASVGETVTITCRASGNIHNYLAWYQQKQGKSPQLLVYYTTTLADGVPSRFSGSGSGTQYSLKINSLQPEDFGSYYCQHFWSTPRTFGGGTKLEIK",
            )
        ]
    )


@tool(
    key="biophi-sapiens-humanize",
    label="BioPhi Sapiens Humanize",
    category="masked_models",
    input_class=BioPhiSapiensHumanizeInput,
    config_class=BioPhiSapiensHumanizeConfig,
    output_class=BioPhiSapiensHumanizeOutput,
    description="Humanize antibody VH/VL sequences with the Sapiens language model (BioPhi)",
    metrics_class=SapiensHumanization,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["antibodies"],
    iterable_output_field="humanizations",
    max_chunk_size=256,
)
def run_biophi_sapiens_humanize(
    inputs: BioPhiSapiensHumanizeInput,
    config: BioPhiSapiensHumanizeConfig,
    instance: Any = None,
) -> BioPhiSapiensHumanizeOutput:
    """Humanize antibodies with BioPhi's Sapiens method.

    Sapiens is a masked language model trained on human antibody repertoires from OAS. Each
    iteration takes Sapiens' most likely residue at every position of the chain and grafts the
    parental CDRs back (unless ``humanize_cdrs``), exactly as BioPhi's ``sapiens`` command does.

    Args:
        inputs (BioPhiSapiensHumanizeInput): Antibodies to humanize.
        config (BioPhiSapiensHumanizeConfig): Numbering and humanization settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        BioPhiSapiensHumanizeOutput: One humanization per antibody, index-aligned with the inputs.
    """
    logger.debug("Using local venv for BioPhi Sapiens humanization")
    output_data = ToolInstance.dispatch(
        "biophi",
        {
            "operation": "humanize",
            "antibodies": [[ab.heavy_chain, ab.light_chain] for ab in inputs.antibodies],
            "scheme": config.scheme,
            "cdr_definition": config.cdr_definition,
            "iterations": config.iterations,
            "humanize_cdrs": config.humanize_cdrs,
            "backmutate_vernier": config.backmutate_vernier,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    humanizations = []
    for heavy, light in output_data["results"]:
        chains = [SapiensChainHumanization(**chain) if chain else None for chain in (heavy, light)]
        total = sum(len(chain.mutations) for chain in chains if chain is not None)
        humanizations.append(SapiensHumanization(heavy_chain=chains[0], light_chain=chains[1], num_mutations=total))
    return BioPhiSapiensHumanizeOutput(
        humanizations=humanizations,
        metadata={"num_antibodies": len(inputs.antibodies), "iterations": config.iterations, "scheme": config.scheme},
    )
