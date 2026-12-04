"""Shared ImmuneBuilder configuration, metrics and output."""

from typing import Any, ClassVar, Literal

from pydantic import Field

from proto_tools.entities.antibody import Antibody
from proto_tools.entities.complex import Chain
from proto_tools.entities.structures.structure import BFactorType, Structure
from proto_tools.utils import BaseConfig, ConfigField, ToolInstance
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS
from proto_tools.utils.tool_io import Metrics, MetricSpec

# Numbering schemes ImmuneBuilder can write into the output model.
NumberingScheme = Literal["imgt", "chothia", "kabat", "aho", "wolfguy", "martin", "raw"]

_STANDARD_AMINO_ACIDS = frozenset(PROTEIN_AMINO_ACIDS)


def check_standard_residues(antibodies: list[Antibody]) -> None:
    """Require the 20 standard uppercase amino acids in every given chain."""
    for index, antibody in enumerate(antibodies):
        for label, sequence in (("heavy_chain", antibody.heavy_chain), ("light_chain", antibody.light_chain)):
            invalid = sorted(set(sequence or "") - _STANDARD_AMINO_ACIDS)
            if invalid:
                raise ValueError(
                    f"antibodies[{index}].{label} has non-standard residue(s) {invalid}; "
                    "give variable-region sequences of the 20 standard uppercase amino acids"
                )


def input_chains(antibody: Antibody) -> list[Chain]:
    """The input chains of one antibody, with the IDs the worker writes: ``H`` heavy, ``L`` light."""
    return [
        Chain(id=chain_id, sequence=sequence, entity_type="protein")
        for chain_id, sequence in (("H", antibody.heavy_chain), ("L", antibody.light_chain))
        if sequence is not None
    ]


class ImmuneBuilderMetrics(Metrics):
    """Error estimates of one ImmuneBuilder model.

    ImmuneBuilder predicts each structure with four networks and estimates every residue's error
    as the root-mean-square deviation of its CA among the four aligned predictions. The same
    per-residue values are written to the model's B-factor column.

    Metrics documented in ``metric_spec``:
        mean_error (float): Mean per-residue error estimate in Å.
        max_error (float): Largest per-residue error estimate in Å.
        residue_errors (list[float]): Per-residue error estimates in Å, in model order.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "mean_error": {
            "description": "Mean per-residue error estimate (CA spread across the four models).",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": None,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "max_error": {
            "description": "Largest per-residue error estimate; CDR-H3 usually dominates.",
            "availability": "always",
            "type": "float",
            "min": 0.0,
            "max": None,
            "unit": "Å",
            "better_values_are": "lower",
        },
        "residue_errors": {
            "description": "Per-residue error estimates in model residue order (also the B-factors).",
            "availability": "always",
            "type": "list[float]",
            "min": 0.0,
            "max": None,
            "unit": "Å",
            "better_values_are": "lower",
        },
    }
    primary_metric: str | None = Field(
        default="mean_error",
        title="Primary Metric",
        description="Headline metric used to rank results.",
    )


class ImmuneBuilderConfig(BaseConfig):
    """Configuration shared by the ImmuneBuilder tools.

    Attributes:
        numbering_scheme (NumberingScheme): Residue numbering written into the model.
        refine (bool): Refine the top-ranked model with OpenMM, as ImmuneBuilder's command line does.
        check_for_strained_bonds (bool): During refinement, detect and rebuild strained side chains.
    """

    numbering_scheme: NumberingScheme = ConfigField(
        default="imgt",
        title="Numbering Scheme",
        description="Residue numbering written into the output model (ImmuneBuilder default: imgt).",
    )
    refine: bool = ConfigField(
        default=True,
        title="Refine",
        description="Refine the top-ranked model with OpenMM (off returns the raw network output).",
    )
    check_for_strained_bonds: bool = ConfigField(
        default=True,
        title="Check Strained Bonds",
        description="During refinement, rebuild side chains with strained bonds (slightly slower).",
    )


def predict_immunebuilder_structures(
    model: Literal["abodybuilder2", "nanobodybuilder2"],
    antibodies: list[Antibody],
    config: ImmuneBuilderConfig,
    instance: Any,
) -> list[Structure]:
    """Dispatch one ImmuneBuilder model and wrap each predicted PDB as a Structure.

    The structures are as the worker wrote them; callers type them from :func:`input_chains`
    with ``align_with_input``.
    """
    output_data = ToolInstance.dispatch(
        "immunebuilder",
        {
            "operation": "predict",
            "model": model,
            "antibodies": [[ab.heavy_chain, ab.light_chain] for ab in antibodies],
            "numbering_scheme": config.numbering_scheme,
            "refine": config.refine,
            "check_for_strained_bonds": config.check_for_strained_bonds,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )
    structures = []
    for record in output_data["results"]:
        errors = record["residue_errors"]
        structures.append(
            Structure(
                structure=record["pdb"],
                structure_format="pdb",
                b_factor_type=BFactorType.UNKNOWN,
                source=f"immunebuilder-{model}",
                metrics=ImmuneBuilderMetrics(
                    mean_error=sum(errors) / len(errors),
                    max_error=max(errors),
                    residue_errors=errors,
                ),
            )
        )
    return structures
