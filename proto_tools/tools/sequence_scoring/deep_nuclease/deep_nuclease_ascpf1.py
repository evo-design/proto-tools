"""Seq-deepCpf1 sequence-based AsCpf1 (Cas12a) guide activity scoring."""

import logging
from typing import Any

from pydantic import field_validator

from proto_tools.tools.sequence_scoring.deep_nuclease.shared_data_models import (
    GuideActivityMetrics,
    GuideActivityOutput,
    build_output,
    normalize_contexts,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, InputField
from proto_tools.utils.sequence import check_guide_context
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

SEQ_DEEPCPF1_MODEL = "Seq-deepCpf1 (Kim et al. 2018)"


# ============================================================================
# Data Models
# ============================================================================
# Input:
class DeepNucleaseAsCpf1Input(BaseToolInput):
    """Thirty-four-nucleotide AsCpf1 target contexts to score.

    Attributes:
        sequences (list[str]): Contexts arranged as 4-nt upstream flank, 4-nt
            TTTV PAM, 23-nt protospacer, and 3-nt downstream flank.
    """

    sequences: list[str] = InputField(
        title="Target Contexts",
        description="34-nt DNA contexts: 4-nt flank + TTTV PAM + 23-nt protospacer + 3-nt flank",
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
        """Check the 34-nt layout and the TTT of the PAM at positions 5-7."""
        normalized = []
        for index, sequence in enumerate(sequences):
            context = check_guide_context(index, sequence, 34)
            if context[4:7] != "TTT":
                raise ValueError(f"sequences[{index}] must contain a TTTV PAM at positions 5-8")
            normalized.append(context)
        return normalized


# Config:
class DeepNucleaseAsCpf1Config(BaseConfig):
    """Seq-deepCpf1 has no tunable settings; the published model is fixed."""


# Output:
DeepNucleaseAsCpf1Output = GuideActivityOutput


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> DeepNucleaseAsCpf1Input:
    """Return the first target in the upstream DeepCpf1 example input."""
    return DeepNucleaseAsCpf1Input(sequences=["TGACTTTGAATGGAGTCGTGAGCGCAAGAACGCT"])


@tool(
    key="deep-nuclease-ascpf1",
    label="Seq-deepCpf1 On-Target Score",
    category="sequence_scoring",
    input_class=DeepNucleaseAsCpf1Input,
    config_class=DeepNucleaseAsCpf1Config,
    output_class=DeepNucleaseAsCpf1Output,
    metrics_class=GuideActivityMetrics,
    description="Predict AsCpf1 (Cas12a) guide activity (indel frequency) with Seq-deepCpf1",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=10000,
    cacheable=True,
)
def run_deep_nuclease_ascpf1(
    inputs: DeepNucleaseAsCpf1Input, config: DeepNucleaseAsCpf1Config, instance: Any = None
) -> DeepNucleaseAsCpf1Output:
    """Score AsCpf1 target contexts with the sequence-only DeepCpf1 model.

    This is Seq-deepCpf1, the published model without chromatin accessibility.

    Args:
        inputs (DeepNucleaseAsCpf1Input): 34-nt target contexts with a TTTV PAM.
        config (DeepNucleaseAsCpf1Config): Execution settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DeepNucleaseAsCpf1Output: Predicted indel frequency per context, in input order.

    Examples:
        >>> result = run_deep_nuclease_ascpf1(
        ...     DeepNucleaseAsCpf1Input(sequences=["TGACTTTGAATGGAGTCGTGAGCGCAAGAACGCT"]), DeepNucleaseAsCpf1Config()
        ... )
        >>> round(result.results[0].metrics.score, 2)
        55.7
    """
    logger.debug("Scoring %d AsCpf1 contexts with Seq-deepCpf1", len(inputs.sequences))
    payload = ToolInstance.dispatch(
        "deep_nuclease",
        {"operation": "ascpf1", "sequences": inputs.sequences, "device": "cpu"},
        instance=instance,
        config=config,
    )
    return build_output(inputs.sequences, payload["scores"], SEQ_DEEPCPF1_MODEL, slice(8, 31), slice(4, 8))
