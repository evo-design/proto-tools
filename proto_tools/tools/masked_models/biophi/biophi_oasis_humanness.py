"""BioPhi OASis antibody humanness tool."""

import logging
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from proto_tools.tools.masked_models.biophi.biophi_sapiens_humanize import example_input as _humanize_example
from proto_tools.tools.masked_models.biophi.shared_data_models import BioPhiInput, BioPhiNumberingConfig
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseToolOutput, ConfigField, ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# Input:
BioPhiOASisHumannessInput = BioPhiInput


def _fraction_spec(description: str) -> MetricSpec:
    """Spec for a fraction-valued metric where higher means more human."""
    return {
        "description": description,
        "availability": "always",
        "type": "float",
        "min": 0.0,
        "max": 1.0,
        "unit": None,
        "better_values_are": "higher",
    }


class OASisChainHumanness(BaseModel):
    """OASis humanness of one variable-region chain.

    Attributes:
        chain_type (str): ANARCI chain type: ``H``, ``K`` or ``L``.
        oasis_identity (float): Fraction of the chain's 9-mer peptides that are human.
        oasis_percentile (float): Percentile of ``oasis_identity`` among human therapeutic-like
            OAS chains of the same type, as a fraction in [0, 1].
        germline_content (float): Fraction of residues matching the closest human V/J germlines.
        num_peptides (int): Overlapping 9-mers in the chain.
        num_human_peptides (int): 9-mers seen in at least ``min_fraction_subjects`` of OAS subjects.
        v_germline (str): Closest human V germline.
        j_germline (str): Closest human J germline.
    """

    chain_type: str = Field(title="Chain Type", description="ANARCI chain type: H, K or L.")
    oasis_identity: float = Field(title="OASis Identity", description="Fraction of 9-mer peptides that are human.")
    oasis_percentile: float = Field(
        title="OASis Percentile", description="Percentile of the identity among OAS chains of the same type (0-1)."
    )
    germline_content: float = Field(
        title="Germline Content", description="Fraction of residues matching the closest human V/J germlines."
    )
    num_peptides: int = Field(title="Peptides", description="Overlapping 9-mer peptides in the chain.")
    num_human_peptides: int = Field(title="Human Peptides", description="9-mers found in enough OAS subjects.")
    v_germline: str = Field(title="V Germline", description="Closest human V germline.")
    j_germline: str = Field(title="J Germline", description="Closest human J germline.")


class OASisHumanness(Metrics):
    """OASis humanness of one antibody.

    Metrics documented in ``metric_spec``:
        oasis_identity (float): Fraction of human 9-mers over both chains.
        oasis_percentile (float): Percentile of that identity among OAS antibodies (0-1).
        germline_content (float): Fraction of residues matching the closest human germlines.

    Attributes:
        heavy_chain (OASisChainHumanness | None): VH humanness, or None when no VH was given.
        light_chain (OASisChainHumanness | None): VL humanness, or None when no VL was given.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "oasis_identity": _fraction_spec("Fraction of human 9-mer peptides over both chains."),
        "oasis_percentile": _fraction_spec("Percentile of the OASis identity among OAS antibodies."),
        "germline_content": _fraction_spec("Fraction of residues matching human germlines."),
    }
    primary_metric: str | None = Field(
        default="oasis_identity",
        title="Primary Metric",
        description="Headline metric used to rank results.",
    )

    heavy_chain: OASisChainHumanness | None = Field(
        default=None, title="Heavy Chain", description="VH humanness, or None when no VH was given."
    )
    light_chain: OASisChainHumanness | None = Field(
        default=None, title="Light Chain", description="VL humanness, or None when no VL was given."
    )


class BioPhiOASisHumannessConfig(BioPhiNumberingConfig):
    """Configuration for OASis humanness.

    Attributes:
        scheme (NumberingScheme): ANARCI numbering scheme.
        cdr_definition (CDRDefinition): CDR definition.
        min_fraction_subjects (float): Fraction of OAS subjects a 9-mer must appear in to count
            as human. BioPhi's presets: loose 0.01, relaxed 0.1 (default), medium 0.5, strict 0.9.
    """

    min_fraction_subjects: float = ConfigField(
        default=0.1,
        gt=0.0,
        lt=1.0,
        title="Min Fraction of Subjects",
        description="Fraction of OAS subjects a 9-mer must occur in to be human (BioPhi default 0.1).",
    )


class BioPhiOASisHumannessOutput(BaseToolOutput):
    """Output from OASis humanness.

    Attributes:
        humanness (list[OASisHumanness]): One result per input antibody, index-aligned.
    """

    humanness: list[OASisHumanness] = Field(
        default_factory=list,
        title="Humanness",
        description="One OASis humanness result per input antibody, index-aligned with the inputs.",
    )

    @property
    def output_format_options(self) -> list[str]:
        """Valid export formats."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write one row per antibody, or the full result as JSON."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        columns = ["index", "oasis_identity", "oasis_percentile", "germline_content"]
        for label in ("vh", "vl"):
            columns += [f"{label}_oasis_identity", f"{label}_oasis_percentile", f"{label}_v_germline"]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for index, result in enumerate(self.humanness):
                row: dict[str, Any] = {"index": index, **dict(result.items())}
                for label, chain in (("vh", result.heavy_chain), ("vl", result.light_chain)):
                    if chain is not None:
                        row[f"{label}_oasis_identity"] = chain.oasis_identity
                        row[f"{label}_oasis_percentile"] = chain.oasis_percentile
                        row[f"{label}_v_germline"] = chain.v_germline
                writer.writerow(row)


def example_input() -> BioPhiOASisHumannessInput:
    """Minimal valid input for testing and examples."""
    return _humanize_example()


@tool(
    key="biophi-oasis-humanness",
    label="BioPhi OASis Humanness",
    category="masked_models",
    input_class=BioPhiOASisHumannessInput,
    config_class=BioPhiOASisHumannessConfig,
    output_class=BioPhiOASisHumannessOutput,
    description="Score antibody humanness by 9-mer peptide prevalence in OAS (BioPhi OASis)",
    metrics_class=OASisHumanness,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["antibodies"],
    iterable_output_field="humanness",
    max_chunk_size=256,
)
def run_biophi_oasis_humanness(
    inputs: BioPhiOASisHumannessInput,
    config: BioPhiOASisHumannessConfig,
    instance: Any = None,
) -> BioPhiOASisHumannessOutput:
    """Score antibody humanness with BioPhi's OASis method.

    OASis cuts each chain into overlapping 9-mers and looks each up in a database of peptides from
    the Observed Antibody Space. A 9-mer is human when it appears in at least
    ``min_fraction_subjects`` of human subjects; OASis identity is the fraction of human 9-mers,
    and the percentile ranks it against OAS antibodies.

    Args:
        inputs (BioPhiOASisHumannessInput): Antibodies to score.
        config (BioPhiOASisHumannessConfig): Numbering and prevalence threshold.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        BioPhiOASisHumannessOutput: One result per antibody, index-aligned with the inputs.
    """
    logger.debug("Using local venv for BioPhi OASis humanness")
    output_data = ToolInstance.dispatch(
        "biophi",
        {
            "operation": "oasis",
            "antibodies": [[ab.heavy_chain, ab.light_chain] for ab in inputs.antibodies],
            "scheme": config.scheme,
            "cdr_definition": config.cdr_definition,
            "min_fraction_subjects": config.min_fraction_subjects,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    results = []
    for record in output_data["results"]:
        chains = [OASisChainHumanness(**chain) if chain else None for chain in (record["heavy"], record["light"])]
        results.append(
            OASisHumanness(
                heavy_chain=chains[0],
                light_chain=chains[1],
                oasis_identity=record["oasis_identity"],
                oasis_percentile=record["oasis_percentile"],
                germline_content=record["germline_content"],
            )
        )
    return BioPhiOASisHumannessOutput(
        humanness=results,
        metadata={"num_antibodies": len(inputs.antibodies), "min_fraction_subjects": config.min_fraction_subjects},
    )
