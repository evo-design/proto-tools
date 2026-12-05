"""Therapeutic Antibody Profiler (TAP) developability tool."""

import logging
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.entities.antibody import Antibody
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# TAP's --hscale indices, in the order its command line documents them.
HYDROPHOBICITY_SCALES = ("kyte_doolittle", "wimley_white", "hessa", "eisenberg_mclachlan", "black_mould")
HydrophobicityScale = Literal["kyte_doolittle", "wimley_white", "hessa", "eisenberg_mclachlan", "black_mould"]
Flag = Literal["green", "amber", "red", "grey"]

_STANDARD_AMINO_ACIDS = frozenset(PROTEIN_AMINO_ACIDS)


class TAPDevelopabilityInput(BaseToolInput):
    """Paired antibody variable regions for TAP.

    Attributes:
        antibodies (list[Antibody]): Antibodies with both a VH and a VL variable-region sequence.
            A single ``Antibody`` is normalized to a one-element list.
    """

    antibodies: list[Antibody] = InputField(
        title="Antibodies",
        description="Paired antibodies: a VH and a VL variable-region sequence each.",
        min_length=1,
    )

    @field_validator("antibodies", mode="before")
    @classmethod
    def _normalize_to_list(cls, value: Any) -> Any:
        """Normalize a single antibody into a one-element list."""
        if isinstance(value, (Antibody, dict)):
            return [value]
        return value

    @field_validator("antibodies")
    @classmethod
    def _require_paired_standard_chains(cls, antibodies: list[Antibody]) -> list[Antibody]:
        """TAP models a paired Fv, so both chains are required, in the 20 standard residues."""
        for index, antibody in enumerate(antibodies):
            for label, sequence in (("heavy_chain", antibody.heavy_chain), ("light_chain", antibody.light_chain)):
                if sequence is None:
                    raise ValueError(f"antibodies[{index}] has no {label}; TAP profiles paired VH/VL Fvs only")
                invalid = sorted(set(sequence) - _STANDARD_AMINO_ACIDS)
                if invalid:
                    raise ValueError(
                        f"antibodies[{index}].{label} has non-standard residue(s) {invalid}; "
                        "give variable-region sequences of the 20 standard uppercase amino acids"
                    )
        return antibodies


class TAPFlags(BaseModel):
    """TAP's traffic-light flag for each guideline.

    Flags compare each metric with the distribution over clinical-stage therapeutics: ``green``
    is within it, ``amber`` is in its extreme tail, ``red`` is beyond every therapeutic, and
    ``grey`` means the metric could not be computed.

    Attributes:
        total_cdr_length (Flag): Flag for the total IMGT CDR length.
        psh (Flag): Flag for patches of surface hydrophobicity.
        ppc (Flag): Flag for patches of positive charge.
        pnc (Flag): Flag for patches of negative charge.
        sfvcsp (Flag): Flag for the structural Fv charge symmetry parameter.
    """

    total_cdr_length: Flag = Field(title="CDR Length Flag", description="Flag for the total IMGT CDR length.")
    psh: Flag = Field(title="PSH Flag", description="Flag for patches of surface hydrophobicity.")
    ppc: Flag = Field(title="PPC Flag", description="Flag for patches of positive charge.")
    pnc: Flag = Field(title="PNC Flag", description="Flag for patches of negative charge.")
    sfvcsp: Flag = Field(title="SFvCSP Flag", description="Flag for the Fv charge symmetry parameter.")


class TAPProfile(Metrics):
    """TAP developability profile of one antibody.

    Metrics documented in ``metric_spec``:
        total_cdr_length (int): Residues in the six IMGT CDRs.
        cdrh3_length (int): Residues in the IMGT CDR-H3.
        psh (float): Patches of surface hydrophobicity around the CDRs.
        ppc (float): Patches of positive charge around the CDRs.
        pnc (float): Patches of negative charge around the CDRs.
        sfvcsp (float): Structural Fv charge symmetry parameter (VH net charge x VL net charge).
        num_red_flags (int): Guidelines flagged red.
        num_amber_flags (int): Guidelines flagged amber.

    Attributes:
        flags (TAPFlags): Traffic-light flag per guideline.
        heavy_cdrs (dict[str, str]): IMGT CDR-H1/H2/H3 sequences.
        light_cdrs (dict[str, str]): IMGT CDR-L1/L2/L3 sequences.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "total_cdr_length": {
            "description": "Residues in the six IMGT CDRs; TAP flags both short and long totals.",
            "availability": "always",
            "type": "int",
            "min": 0.0,
            "max": None,
            "unit": "residues",
            "better_values_are": "context-dependent",
        },
        "cdrh3_length": {
            "description": "Residues in the IMGT CDR-H3 (not a TAP guideline).",
            "availability": "always",
            "type": "int",
            "min": 0.0,
            "max": None,
            "unit": "residues",
            "better_values_are": "context-dependent",
        },
        "psh": {
            "description": "Patches of surface hydrophobicity in the CDR vicinity; both extremes are flagged.",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": None,
            "unit": None,
            "better_values_are": "context-dependent",
        },
        "ppc": {
            "description": "Patches of positive charge in the CDR vicinity.",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": None,
            "unit": None,
            "better_values_are": "lower",
        },
        "pnc": {
            "description": "Patches of negative charge in the CDR vicinity.",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": None,
            "unit": None,
            "better_values_are": "lower",
        },
        "sfvcsp": {
            "description": "VH net charge times VL net charge; strongly negative values are flagged.",
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "unit": None,
            "better_values_are": "higher",
        },
        "num_red_flags": {
            "description": "TAP guidelines flagged red.",
            "availability": "always",
            "type": "int",
            "min": 0.0,
            "max": 5.0,
            "unit": None,
            "better_values_are": "lower",
        },
        "num_amber_flags": {
            "description": "TAP guidelines flagged amber.",
            "availability": "always",
            "type": "int",
            "min": 0.0,
            "max": 5.0,
            "unit": None,
            "better_values_are": "lower",
        },
    }
    primary_metric: str | None = Field(
        default="num_red_flags",
        title="Primary Metric",
        description="Headline metric used to rank results.",
    )

    flags: TAPFlags = Field(title="Flags", description="Traffic-light flag per TAP guideline.")
    heavy_cdrs: dict[str, str] = Field(title="Heavy CDRs", description="IMGT CDR-H1/H2/H3 sequences.")
    light_cdrs: dict[str, str] = Field(title="Light CDRs", description="IMGT CDR-L1/L2/L3 sequences.")


class TAPDevelopabilityConfig(BaseConfig):
    """Configuration for TAP.

    Attributes:
        hydrophobicity_scale (HydrophobicityScale): Residue hydrophobicity scale for PSH. TAP's
            thresholds were calibrated with Kyte & Doolittle (the default).
    """

    hydrophobicity_scale: HydrophobicityScale = ConfigField(
        default="kyte_doolittle",
        title="Hydrophobicity Scale",
        description="Residue hydrophobicity scale for PSH; TAP's flag thresholds use kyte_doolittle.",
    )


class TAPDevelopabilityOutput(BaseToolOutput):
    """Output from TAP.

    Attributes:
        profiles (list[TAPProfile]): One profile per input antibody, index-aligned.
    """

    profiles: list[TAPProfile] = Field(
        default_factory=list,
        title="Profiles",
        description="One TAP profile per input antibody, index-aligned with the inputs.",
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
        """Write one row per antibody with metrics and flags, or the full result as JSON."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        metrics = list(TAPProfile.metric_spec)
        flags = [f"{name}_flag" for name in TAPFlags.model_fields]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["index", *metrics, *flags])
            writer.writeheader()
            for index, profile in enumerate(self.profiles):
                row: dict[str, Any] = {"index": index, **dict(profile.items())}
                row.update({f"{name}_flag": flag for name, flag in profile.flags.model_dump().items()})
                writer.writerow(row)


def profile_from_record(record: dict[str, Any]) -> TAPProfile:
    """Build a TAPProfile from one worker record, counting the red and amber flags."""
    flags = TAPFlags(**record["flags"])
    colors = list(flags.model_dump().values())
    return TAPProfile(
        total_cdr_length=record["total_cdr_length"],
        cdrh3_length=record["cdrh3_length"],
        psh=record["psh"],
        ppc=record["ppc"],
        pnc=record["pnc"],
        sfvcsp=record["sfvcsp"],
        num_red_flags=colors.count("red"),
        num_amber_flags=colors.count("amber"),
        flags=flags,
        heavy_cdrs=record["heavy_cdrs"],
        light_cdrs=record["light_cdrs"],
    )


def example_input() -> TAPDevelopabilityInput:
    """Minimal valid input for testing and examples."""
    # Trastuzumab Fv (DrugBank DB00072).
    return TAPDevelopabilityInput(
        antibodies=[
            Antibody(
                heavy_chain="EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
                light_chain="DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
            )
        ]
    )


@tool(
    key="tap-developability",
    label="TAP Developability Profile",
    category="structure_scoring",
    input_class=TAPDevelopabilityInput,
    config_class=TAPDevelopabilityConfig,
    output_class=TAPDevelopabilityOutput,
    description="Profile antibody developability against clinical-stage therapeutics (TAP)",
    metrics_class=TAPProfile,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["antibodies"],
    iterable_output_field="profiles",
    max_chunk_size=64,
)
def run_tap_developability(
    inputs: TAPDevelopabilityInput,
    config: TAPDevelopabilityConfig,
    instance: Any = None,
) -> TAPDevelopabilityOutput:
    """Profile antibodies with the Therapeutic Antibody Profiler.

    TAP numbers each chain, models the Fv with ABodyBuilder2, and computes five guidelines on the
    model: total CDR length, patches of surface hydrophobicity (PSH), patches of positive and
    negative charge (PPC, PNC) and the Fv charge symmetry parameter (SFvCSP). Each is flagged
    against the values of clinical-stage therapeutics.

    Args:
        inputs (TAPDevelopabilityInput): Paired antibodies to profile.
        config (TAPDevelopabilityConfig): Hydrophobicity scale.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        TAPDevelopabilityOutput: One profile per antibody, index-aligned with the inputs.
    """
    logger.debug("Using local venv for TAP")
    output_data = ToolInstance.dispatch(
        "tap",
        {
            "operation": "profile",
            "antibodies": [[ab.heavy_chain, ab.light_chain] for ab in inputs.antibodies],
            "hydrophobicity_scale": HYDROPHOBICITY_SCALES.index(config.hydrophobicity_scale),
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    return TAPDevelopabilityOutput(
        profiles=[profile_from_record(record) for record in output_data["results"]],
        metadata={"num_antibodies": len(inputs.antibodies), "hydrophobicity_scale": config.hydrophobicity_scale},
    )
