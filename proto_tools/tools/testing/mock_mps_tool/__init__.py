"""Mock tools for testing backend and accelerator resolution with a native Metal backend."""

from proto_tools.tools.testing.mock_mps_tool.mock_mps_tool import (
    MockMPSToolConfig,
    MockMPSToolInput,
    MockMPSToolOutput,
    MockMPSToolResult,
    run_mock_mps_tool,
)
from proto_tools.tools.testing.mock_mps_tool.mock_mps_tool_pair import MockMPSToolPairConfig, run_mock_mps_tool_pair

__all__ = [
    "MockMPSToolConfig",
    "MockMPSToolInput",
    "MockMPSToolOutput",
    "MockMPSToolPairConfig",
    "MockMPSToolResult",
    "run_mock_mps_tool",
    "run_mock_mps_tool_pair",
]
