"""ABodyBuilder2 paired antibody Fv structure prediction."""

import logging
from typing import Any

from pydantic import field_validator

from proto_tools.entities.antibody import Antibody
from proto_tools.tools.structure_prediction.immunebuilder.shared_data_models import (
    ImmuneBuilderConfig,
    ImmuneBuilderMetrics,
    check_standard_residues,
    input_chains,
    predict_immunebuilder_structures,
)
from proto_tools.tools.structure_prediction.shared_data_models import StructurePredictionOutput, align_with_input
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseToolInput, InputField

logger = logging.getLogger(__name__)


class ABodyBuilder2Input(BaseToolInput):
    """Paired antibody variable regions for ABodyBuilder2.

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
    def _require_paired_chains(cls, antibodies: list[Antibody]) -> list[Antibody]:
        """ABodyBuilder2 models a paired Fv, so both chains are required."""
        for index, antibody in enumerate(antibodies):
            if antibody.heavy_chain is None or antibody.light_chain is None:
                raise ValueError(
                    f"antibodies[{index}] needs both heavy_chain and light_chain; "
                    "use nanobodybuilder2-prediction for single-domain antibodies"
                )
        check_standard_residues(antibodies)
        return antibodies


class ABodyBuilder2Config(ImmuneBuilderConfig):
    """Configuration for ABodyBuilder2.

    Attributes:
        numbering_scheme (NumberingScheme): Residue numbering written into the model.
        refine (bool): Refine the top-ranked model with OpenMM.
        check_for_strained_bonds (bool): During refinement, rebuild strained side chains.
    """


class ABodyBuilder2Output(StructurePredictionOutput):
    """ABodyBuilder2 prediction output.

    Attributes:
        structures (list[Structure]): One Fv model per input antibody (chains ``H`` and ``L``),
            each carrying :class:`ImmuneBuilderMetrics` on ``.metrics`` and per-residue error
            estimates in Å as B-factors.
    """


def example_input() -> ABodyBuilder2Input:
    """Minimal valid input for testing and examples."""
    # Trastuzumab Fv (DrugBank DB00072).
    return ABodyBuilder2Input(
        antibodies=[
            Antibody(
                heavy_chain="EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
                light_chain="DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
            )
        ]
    )


@tool(
    key="abodybuilder2-prediction",
    label="ABodyBuilder2 Prediction",
    category="structure_prediction",
    input_class=ABodyBuilder2Input,
    config_class=ABodyBuilder2Config,
    output_class=ABodyBuilder2Output,
    description="Predict paired antibody Fv structures with ABodyBuilder2 (ImmuneBuilder)",
    metrics_class=ImmuneBuilderMetrics,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["antibodies"],
    iterable_output_field="structures",
    max_chunk_size=64,
)
def run_abodybuilder2_prediction(
    inputs: ABodyBuilder2Input,
    config: ABodyBuilder2Config,
    instance: Any = None,
) -> ABodyBuilder2Output:
    """Predict antibody Fv structures with ABodyBuilder2.

    ABodyBuilder2 numbers each chain with ANARCI, predicts the Fv with four structure-module
    networks, keeps the prediction closest to their consensus and, by default, refines it with
    OpenMM. Residues outside the numbered variable domains are dropped.

    Args:
        inputs (ABodyBuilder2Input): Paired antibodies to model.
        config (ABodyBuilder2Config): Numbering and refinement settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        ABodyBuilder2Output: One structure per antibody, index-aligned with the inputs.
    """
    logger.debug("Using local venv for ABodyBuilder2")
    predicted = predict_immunebuilder_structures("abodybuilder2", inputs.antibodies, config, instance)
    structures = [
        align_with_input(structure, input_chains(antibody))
        for antibody, structure in zip(inputs.antibodies, predicted, strict=True)
    ]
    return ABodyBuilder2Output(structures=structures, metadata={"num_antibodies": len(inputs.antibodies)})
