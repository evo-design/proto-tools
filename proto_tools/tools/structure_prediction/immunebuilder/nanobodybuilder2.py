"""NanoBodyBuilder2 single-domain antibody (VHH) structure prediction."""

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


class NanoBodyBuilder2Input(BaseToolInput):
    """Single-domain antibodies (nanobodies, VHHs) for NanoBodyBuilder2.

    Attributes:
        antibodies (list[Antibody]): Nanobodies given as a ``heavy_chain`` variable domain with
            no light chain. A single ``Antibody`` is normalized to a one-element list.
    """

    antibodies: list[Antibody] = InputField(
        title="Nanobodies",
        description="Nanobodies: a heavy_chain VHH sequence each, with no light chain.",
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
    def _require_heavy_only(cls, antibodies: list[Antibody]) -> list[Antibody]:
        """NanoBodyBuilder2 models a lone heavy-chain domain."""
        for index, antibody in enumerate(antibodies):
            if antibody.heavy_chain is None or antibody.light_chain is not None:
                raise ValueError(
                    f"antibodies[{index}] must have a heavy_chain and no light_chain; "
                    "use abodybuilder2-prediction for paired antibodies"
                )
        check_standard_residues(antibodies)
        return antibodies


class NanoBodyBuilder2Config(ImmuneBuilderConfig):
    """Configuration for NanoBodyBuilder2.

    Attributes:
        numbering_scheme (NumberingScheme): Residue numbering written into the model.
        refine (bool): Refine the top-ranked model with OpenMM.
        check_for_strained_bonds (bool): During refinement, rebuild strained side chains.
    """


class NanoBodyBuilder2Output(StructurePredictionOutput):
    """NanoBodyBuilder2 prediction output.

    Attributes:
        structures (list[Structure]): One model per input nanobody (chain ``H``), each carrying
            :class:`ImmuneBuilderMetrics` on ``.metrics`` and per-residue error estimates in Å
            as B-factors.
    """


def example_input() -> NanoBodyBuilder2Input:
    """Minimal valid input for testing and examples."""
    # Anti-GFP "enhancer" nanobody (PDB 3K1K).
    return NanoBodyBuilder2Input(
        antibodies=[
            Antibody(
                heavy_chain="QVQLVESGGALVQPGGSLRLSCAASGFPVNRYSMRWYRQAPGKEREWVAGMSSAGDRSSYEDSVKGRFTISRDDARNTVYLQMNSLKPEDTAVYYCNVNVGFEYWGQGTQVTVSS"
            )
        ]
    )


@tool(
    key="nanobodybuilder2-prediction",
    label="NanoBodyBuilder2 Prediction",
    category="structure_prediction",
    input_class=NanoBodyBuilder2Input,
    config_class=NanoBodyBuilder2Config,
    output_class=NanoBodyBuilder2Output,
    description="Predict nanobody (VHH) structures with NanoBodyBuilder2 (ImmuneBuilder)",
    metrics_class=ImmuneBuilderMetrics,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["antibodies"],
    iterable_output_field="structures",
    max_chunk_size=64,
)
def run_nanobodybuilder2_prediction(
    inputs: NanoBodyBuilder2Input,
    config: NanoBodyBuilder2Config,
    instance: Any = None,
) -> NanoBodyBuilder2Output:
    """Predict nanobody structures with NanoBodyBuilder2.

    NanoBodyBuilder2 numbers the VHH with ANARCI, predicts it with four structure-module networks,
    keeps the prediction closest to their consensus and, by default, refines it with OpenMM.

    Args:
        inputs (NanoBodyBuilder2Input): Nanobodies to model.
        config (NanoBodyBuilder2Config): Numbering and refinement settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        NanoBodyBuilder2Output: One structure per nanobody, index-aligned with the inputs.
    """
    logger.debug("Using local venv for NanoBodyBuilder2")
    predicted = predict_immunebuilder_structures("nanobodybuilder2", inputs.antibodies, config, instance)
    structures = [
        align_with_input(structure, input_chains(antibody))
        for antibody, structure in zip(inputs.antibodies, predicted, strict=True)
    ]
    return NanoBodyBuilder2Output(structures=structures, metadata={"num_nanobodies": len(inputs.antibodies)})
