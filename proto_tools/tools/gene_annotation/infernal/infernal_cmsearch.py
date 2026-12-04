"""Search nucleotide sequences with covariance models using Infernal cmsearch."""

import logging
from typing import Any

from proto_tools.tools.gene_annotation.infernal.shared_data_models import (
    InfernalConfig,
    InfernalInput,
    InfernalOutput,
    build_dispatch_payload,
    build_output,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

# Example: Escherichia coli tRNA-Phe (pheV), a member of Rfam family RF00005.
_ECOLI_TRNA_PHE = "GCCCGGATAGCTCAGTCGGTAGAGCAGGGGATTGAAAATCCCCGTGTCCTTGGTTCGATTCCGAGTCCGGGCACCA"


# ============================================================================
# Data Models
# ============================================================================
# Input:
InfernalCmsearchInput = InfernalInput
# Output:
InfernalCmsearchOutput = InfernalOutput


# Config:
class InfernalCmsearchConfig(InfernalConfig):
    """Configuration for ``infernal-cmsearch``.

    Attributes:
        cm_database (str): ``"rfam"`` (Rfam 15.1, provisioned by setup) or a path to a CM file.
        evalue_threshold (float): Report hits with E-value at most this (``-E``). Default 10.
        score_threshold (float | None): Report hits with bit score at least this (``-T``),
            replacing the E-value threshold. Default None.
        inclusion_evalue_threshold (float): E-value for marking a hit included (``--incE``). Default 0.01.
        bit_cutoffs (Literal['gathering', 'noise', 'trusted'] | None): Use each model's stored
            GA/NC/TC bit-score cutoffs (``--cut_ga``/``--cut_nc``/``--cut_tc``) for reporting
            and inclusion, in place of the thresholds above. Default None.
        pipeline (Literal['default', 'rfam', 'mid', 'max', 'nohmm', 'hmmonly']): Filter pipeline
            preset (``--rfam``, ``--mid``, ``--max``, ``--nohmm``, ``--hmmonly``). Default ``default``.
        nohmmonly (bool): Use the CM pipeline even for models without structure (``--nohmmonly``).
        strand (Literal['both', 'top', 'bottom']): Strands to search (``--toponly``/``--bottomonly``).
        z_value (float | None): Search-space size in Mb for E-values (``-Z``). Default None.
        num_threads (int): Worker threads (``--cpu``); 0 uses every CPU the process may run on.
    """


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return InfernalCmsearchInput(sequences=[_ECOLI_TRNA_PHE])


@tool(
    key="infernal-cmsearch",
    label="Infernal cmsearch",
    category="gene_annotation",
    input_class=InfernalCmsearchInput,
    config_class=InfernalCmsearchConfig,
    output_class=InfernalCmsearchOutput,
    description="Search nucleotide sequences with the models in a CM file (Rfam by default) using cmsearch",
    example_input=example_input,
    cacheable=True,
)
def run_infernal_cmsearch(
    inputs: InfernalCmsearchInput, config: InfernalCmsearchConfig, instance: Any = None
) -> InfernalCmsearchOutput:
    """Search all input sequences, as one target database, with each model in a CM file.

    cmsearch treats the CM file as the query and the sequences together as the
    target database, so E-values scale with the total length of all sequences
    in the call unless ``z_value`` fixes the search space. The call is therefore
    not split per sequence.

    Args:
        inputs (InfernalCmsearchInput): DNA or RNA sequences, searched together.
        config (InfernalCmsearchConfig): CM file and reporting thresholds.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        InfernalCmsearchOutput: One result per input sequence with its hits, best first.

    Examples:
        >>> result = run_infernal_cmsearch(
        ...     InfernalCmsearchInput(
        ...         sequences=["GCCCGGATAGCTCAGTCGGTAGAGCAGGGGATTGAAAATCCCCGTGTCCTTGGTTCGATTCCGAGTCCGGGCACCA"]
        ...     ),
        ...     InfernalCmsearchConfig(cm_database="/path/to/RF00005.cm"),
        ... )
        >>> result.num_hits
        1
    """
    logger.debug("Running Infernal cmsearch on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "infernal",
        build_dispatch_payload("cmsearch", inputs.sequences, config),
        instance=instance,
        config=config,
    )
    return build_output(output_data, config)
