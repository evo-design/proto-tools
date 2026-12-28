"""Test that a request for two Apple GPUs is refused, since a Mac has one.

The pair tool needs two devices and shares the mock MPS tool's backends and environment.
"""

from __future__ import annotations

from typing import Any

from proto_tools.tools.testing.mock_mps_tool.mock_mps_tool import (
    MockMPSToolConfig,
    MockMPSToolInput,
    MockMPSToolOutput,
    dispatch_mock_mps,
    example_input,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField


class MockMPSToolPairConfig(MockMPSToolConfig):
    """Config for the mock MPS pair tool, which needs two devices.

    Attributes:
        precision (str): Compute precision. ``mock_metal`` does not implement ``"fp64"``.
        hidden_size (int): Hidden layer size.
        memory_mb (int): Accelerator memory to allocate via buffer.
        device (str): Device specification for two devices.
    """

    device: str = ConfigField(
        default="gpux2",
        title="Device",
        description="Device spec for 2 devices (gpux2, gpu:0,1)",
        include_in_key=False,
    )


@tool(
    key="mock-mps-tool-pair",
    label="Mock MPS Tool Pair",
    category="testing",
    input_class=MockMPSToolInput,
    config_class=MockMPSToolPairConfig,
    output_class=MockMPSToolOutput,
    description="Mock MPS tool that needs two devices, for testing device count refusals",
    uses_gpu=True,
    device_count="2",
    example_input=example_input,
    iterable_input_fields=["data_items"],
    iterable_output_field="results",
    max_chunk_size=None,
)
def run_mock_mps_tool_pair(
    inputs: MockMPSToolInput,
    config: MockMPSToolPairConfig,
    instance: Any = None,
) -> MockMPSToolOutput:
    """Run the mock MPS tool pair on two devices."""
    return dispatch_mock_mps(inputs, config, instance)
