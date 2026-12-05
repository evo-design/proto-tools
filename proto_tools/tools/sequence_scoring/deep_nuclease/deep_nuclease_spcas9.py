"""DeepSpCas9 sequence-based SpCas9 guide activity scoring."""

import logging
from typing import Any

from pydantic import field_validator

from proto_tools.tools.sequence_scoring.deep_nuclease.shared_data_models import (
    GuideActivityMetrics,
    GuideActivityOutput,
    build_output,
    check_context,
    normalize_contexts,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, InputField
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

DEEPSPCAS9_MODEL = "DeepSpCas9 (Kim et al. 2019)"


# ============================================================================
# Data Models
# ============================================================================
# Input:
class DeepNucleaseSpCas9Input(BaseToolInput):
    """Thirty-nucleotide SpCas9 target contexts to score.

    Attributes:
        sequences (list[str]): Contexts arranged as 4-nt upstream flank,
            20-nt protospacer, 3-nt NGG PAM, and 3-nt downstream flank.
    """

    sequences: list[str] = InputField(
        title="Target Contexts",
        description="30-nt DNA contexts: 4-nt flank + 20-nt protospacer + NGG PAM + 3-nt flank",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_list(cls, value: Any) -> list[Any]:
        """Normalize a single context to a one-item batch."""
        return normalize_contexts(value)

    @field_validator("sequences")
    @classmethod
    def _validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Check the 30-nt layout and the NGG PAM at positions 25-27."""
        normalized = []
        for index, sequence in enumerate(sequences):
            context = check_context(index, sequence, 30)
            if context[25:27] != "GG":
                raise ValueError(f"sequences[{index}] must contain an NGG PAM at positions 25-27")
            normalized.append(context)
        return normalized


# Config:
class DeepNucleaseSpCas9Config(BaseConfig):
    """DeepSpCas9 has no tunable settings; the published model is fixed."""


# Output:
DeepNucleaseSpCas9Output = GuideActivityOutput


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> DeepNucleaseSpCas9Input:
    """Return a target context from the genet documentation."""
    return DeepNucleaseSpCas9Input(sequences=["TCACCTTCGTTTTTTTCCTTCTGCAGGAGG"])


@tool(
    key="deep-nuclease-spcas9",
    label="DeepSpCas9 On-Target Score",
    category="sequence_scoring",
    input_class=DeepNucleaseSpCas9Input,
    config_class=DeepNucleaseSpCas9Config,
    output_class=DeepNucleaseSpCas9Output,
    metrics_class=GuideActivityMetrics,
    description="Predict SpCas9 guide activity (indel frequency) with DeepSpCas9",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=10000,
    cacheable=True,
)
def run_deep_nuclease_spcas9(
    inputs: DeepNucleaseSpCas9Input, config: DeepNucleaseSpCas9Config, instance: Any = None
) -> DeepNucleaseSpCas9Output:
    """Score SpCas9 target contexts with the published DeepSpCas9 model.

    Args:
        inputs (DeepNucleaseSpCas9Input): 30-nt target contexts with an NGG PAM.
        config (DeepNucleaseSpCas9Config): Execution settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepNucleaseSpCas9Output: Predicted indel frequency per context, in input order.

    Examples:
        >>> result = run_deep_nuclease_spcas9(
        ...     DeepNucleaseSpCas9Input(sequences=["TCACCTTCGTTTTTTTCCTTCTGCAGGAGG"]), DeepNucleaseSpCas9Config()
        ... )
        >>> result.results[0].protospacer
        'CTTCGTTTTTTTCCTTCTGC'
    """
    logger.debug("Scoring %d SpCas9 contexts with DeepSpCas9", len(inputs.sequences))
    payload = ToolInstance.dispatch(
        "deep_nuclease",
        {"operation": "spcas9", "sequences": inputs.sequences, "device": "cpu"},
        instance=instance,
        config=config,
    )
    return build_output(inputs.sequences, payload["scores"], DEEPSPCAS9_MODEL, slice(4, 24), slice(24, 27))
