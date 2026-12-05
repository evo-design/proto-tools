"""Annotate nucleotide sequences with RNA families using Infernal cmscan."""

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
InfernalCmscanInput = InfernalInput
# Output:
InfernalCmscanOutput = InfernalOutput


# Config:
class InfernalCmscanConfig(InfernalConfig):
    """Configuration for ``infernal-cmscan``.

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
    return InfernalCmscanInput(sequences=[_ECOLI_TRNA_PHE])


@tool(
    key="infernal-cmscan",
    label="Infernal cmscan",
    category="gene_annotation",
    input_class=InfernalCmscanInput,
    config_class=InfernalCmscanConfig,
    output_class=InfernalCmscanOutput,
    description="Scan nucleotide sequences against a covariance-model database (Rfam by default) with cmscan",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=64,
    cacheable=True,
)
def run_infernal_cmscan(
    inputs: InfernalCmscanInput, config: InfernalCmscanConfig, instance: Any = None
) -> InfernalCmscanOutput:
    """Scan each sequence against every covariance model in a CM database.

    cmscan treats each input sequence as a query and the CM database as the
    target, so each sequence's E-values depend only on that sequence's length.
    The default database is Rfam 15.1, which ``setup.sh`` downloads and presses.

    Args:
        inputs (InfernalCmscanInput): DNA or RNA sequences.
        config (InfernalCmscanConfig): CM database and reporting thresholds.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        InfernalCmscanOutput: One result per input sequence with its hits, best first.

    Examples:
        >>> result = run_infernal_cmscan(
        ...     InfernalCmscanInput(
        ...         sequences=["GCCCGGATAGCTCAGTCGGTAGAGCAGGGGATTGAAAATCCCCGTGTCCTTGGTTCGATTCCGAGTCCGGGCACCA"]
        ...     ),
        ...     InfernalCmscanConfig(bit_cutoffs="gathering"),
        ... )
        >>> result.results[0].top_hit.model_accession
        'RF00005'
    """
    logger.debug("Running Infernal cmscan on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "infernal",
        build_dispatch_payload("cmscan", inputs.sequences, config),
        instance=instance,
        config=config,
    )
    return build_output(output_data, config)
