"""The Modal service shared by in-process tools that do local computation.

These tools run in the main process: no GPU, no standalone environment, no model weights.
A tool whose work is a call to someone else's API, or too cheap to be worth a container, is
``local_only`` and never deployed. One that computes is served here, so a remote device can take
its work off the caller's machine. They share one app because each needs only proto-tools itself:
one image and one warm container serve them all, instead of an app per tool.

Each method calls its tool in the container's process.
"""

from typing import Any

import modal

from proto_tools.modal.app import HF_TOKEN_SECRET, SERVICE_RETRIES, get_app_for_service
from proto_tools.modal.base_images import CPU_BASE, with_proto_tools
from proto_tools.modal.manifest import SERVICE_MODAL_TIMEOUTS
from proto_tools.modal.registry import register_tools
from proto_tools.modal.utils import RUNTIME_ENV, env_for, run_tool_call


def _warmup() -> None:
    """Deploy-time: run each tool once so a broken image fails the build rather than the first call."""
    from proto_tools.tools.gene_annotation.crispr_guides.crispr_guides_enumerate import (
        example_input as crispr_example,
    )
    from proto_tools.tools.gene_annotation.crispr_guides.crispr_guides_enumerate import (
        run_crispr_guides_enumerate,
    )
    from proto_tools.tools.structure_scoring.pdockq2.pdockq2 import example_input as pdockq2_example
    from proto_tools.tools.structure_scoring.pdockq2.pdockq2 import run_pdockq2
    from proto_tools.tools.structure_scoring.structure_metrics.structure_metrics import (
        example_input as structure_metrics_example,
    )
    from proto_tools.tools.structure_scoring.structure_metrics.structure_metrics import run_structure_metrics

    run_crispr_guides_enumerate(crispr_example())
    run_pdockq2(pdockq2_example())
    run_structure_metrics(structure_metrics_example())


image = (
    with_proto_tools(CPU_BASE)
    .env(env_for())
    .run_function(_warmup, secrets=[HF_TOKEN_SECRET], include_source=False)
    .env(RUNTIME_ENV)
)


app = get_app_for_service("InProcessService")


@app.cls(
    include_source=False,
    image=image,
    cpu=2,
    timeout=SERVICE_MODAL_TIMEOUTS["InProcessService"],
    retries=SERVICE_RETRIES,
    secrets=[HF_TOKEN_SECRET],
)
@register_tools(
    {
        "crispr-guides-enumerate": "crispr_guides_enumerate",
        "pdockq2": "pdockq2",
        "structure-metrics": "structure_metrics",
    }
)
class InProcessService:
    """Modal service for in-process tools that do local computation."""

    @modal.method()
    def crispr_guides_enumerate(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Enumerate PAM-compatible guide protospacers on both strands of each region.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Guides per region, aligned with the input regions.
        """
        from proto_tools.tools.gene_annotation.crispr_guides.crispr_guides_enumerate import (
            CRISPRGuideEnumerationConfig,
            CRISPRGuideEnumerationInput,
            run_crispr_guides_enumerate,
        )

        return run_tool_call(
            run_crispr_guides_enumerate,
            CRISPRGuideEnumerationInput,
            CRISPRGuideEnumerationConfig,
            input_dict,
            config_dict,
        )

    @modal.method()
    def pdockq2(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Score a complex interface with pDockQ2.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Overall pDockQ2 plus the per-chain interface breakdown.
        """
        from proto_tools.tools.structure_scoring.pdockq2.pdockq2 import PDockQ2Config, PDockQ2Input, run_pdockq2

        return run_tool_call(run_pdockq2, PDockQ2Input, PDockQ2Config, input_dict, config_dict)

    @modal.method()
    def structure_metrics(self, input_dict: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
        """Compute secondary-structure percentages, longest helix, and gyration radius.

        Args:
            input_dict (dict[str, Any]): Mapping of input names to their serialized values.
            config_dict (dict[str, Any]): Mapping of configuration parameter names to values.

        Returns:
            dict[str, Any]: Per-structure quality metrics, aligned with the input structures.
        """
        from proto_tools.tools.structure_scoring.structure_metrics.structure_metrics import (
            StructureMetricsConfig,
            StructureMetricsInput,
            run_structure_metrics,
        )

        return run_tool_call(
            run_structure_metrics, StructureMetricsInput, StructureMetricsConfig, input_dict, config_dict
        )
