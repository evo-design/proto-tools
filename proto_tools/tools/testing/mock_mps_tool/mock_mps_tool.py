"""Test backend and accelerator resolution with a small PyTorch model that also runs on the Apple GPU.

The tool implements ``reference`` on cpu and cuda, and ``mock_metal`` on cpu and mps, so it stands
in for a toolkit with a native Metal backend. ``mock_metal`` runs its own pure-Python worker in its
own environment, from ``standalone_mock_metal/``. On an Apple silicon Mac a default call resolves to
``mock_metal`` on mps. Elsewhere it resolves to ``reference`` on cuda, or falls back to cpu.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from proto_tools.backends import REFERENCE, BackendDevices
from proto_tools.tools.testing.mock_mps_tool._backend import MOCK_METAL
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import (
    BaseToolInput,
    BaseToolOutput,
    ConfigField,
    GPUToolConfig,
    InputField,
    ToolInstance,
)

# ============================================================================
# Input / Config / Output
# ============================================================================


class MockMPSToolInput(BaseToolInput):
    """Input for the mock MPS tool.

    Attributes:
        data_items (list[list[float]]): Data vectors to pass through the model.
    """

    data_items: list[list[float]] = InputField(
        default=[[1.0, 2.0, 3.0, 4.0]],
        title="Data Items",
        description="List of data items to process (each is a 4-element float vector)",
    )


class MockMPSToolConfig(GPUToolConfig):
    """Config for the mock MPS tool.

    Attributes:
        precision (str): Compute precision. ``mock_metal`` does not implement ``"fp64"``.
        hidden_size (int): Hidden layer size.
        memory_mb (int): Accelerator memory to allocate via buffer.
    """

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, MOCK_METAL: {"cpu", "mps"}}

    def cpu_warning(self) -> str | None:
        """A mock tool runs anywhere, so tests stay quiet."""
        return None

    precision: str = ConfigField(
        default="fp32",
        title="Precision",
        description="Compute precision; mock_metal does not implement fp64",
        backend_incompatible_values={MOCK_METAL: ("fp64",)},
    )

    hidden_size: int = ConfigField(
        default=128,
        title="Hidden Size",
        description="Hidden layer size (affects memory)",
        reload_on_change=True,
    )

    memory_mb: int = ConfigField(
        default=64,
        title="Memory (MB)",
        description="Accelerator memory to allocate via buffer tensor (MB)",
        reload_on_change=True,
    )


class MockMPSToolResult(BaseModel):
    """Single result from the mock MPS tool."""

    result: list[float] = Field(title="Result", description="Output from the model")
    device_used: str = Field(title="Device Used", description="Device the model ran on")


class MockMPSToolOutput(BaseToolOutput):
    """Output from the mock MPS tool.

    Attributes:
        results (list[MockMPSToolResult]): One result per input data item.
    """

    results: list[MockMPSToolResult] = Field(
        title="Results", description="Results from the model, one per input data item"
    )

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "json"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        if file_format != "json":
            raise ValueError(f"Unsupported format: {file_format}")
        with open(Path(export_path).with_suffix(".json"), "w") as f:
            json.dump({"results": [r.model_dump() for r in self.results]}, f, indent=2)


# ============================================================================
# Tool Implementation
# ============================================================================


def example_input() -> MockMPSToolInput:
    """Minimal valid input for testing and examples."""
    return MockMPSToolInput()


def dispatch_mock_mps(inputs: MockMPSToolInput, config: MockMPSToolConfig, instance: Any) -> MockMPSToolOutput:
    """Run the mock model on ``config.device`` in the toolkit's environment."""
    result = ToolInstance.dispatch(
        "mock_mps_tool",
        {
            "data_items": [list(item) for item in inputs.data_items],
            "device": config.device,
            "hidden_size": config.hidden_size,
            "memory_mb": config.memory_mb,
            "seed": config.seed,
        },
        instance=instance,
        config=config,
    )
    return MockMPSToolOutput(**result)


@tool(
    key="mock-mps-tool-run",
    label="Mock MPS Tool",
    category="testing",
    input_class=MockMPSToolInput,
    config_class=MockMPSToolConfig,
    output_class=MockMPSToolOutput,
    description="Minimal PyTorch tool with a mock Metal backend, for testing accelerator resolution",
    uses_gpu=True,
    device_count="1",
    example_input=example_input,
    iterable_input_fields=["data_items"],
    iterable_output_field="results",
    max_chunk_size=None,
)
def run_mock_mps_tool(
    inputs: MockMPSToolInput,
    config: MockMPSToolConfig,
    instance: Any = None,
) -> MockMPSToolOutput:
    """Run the mock MPS tool (a tiny model on the resolved device)."""
    return dispatch_mock_mps(inputs, config, instance)
