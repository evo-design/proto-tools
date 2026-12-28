"""Test allocation, movement, and eviction with a two-GPU PyTorch mock.

A minimal 2-GPU PyTorch tool designed for testing multi-device allocation,
movement, and eviction. It loads two tiny models (one per GPU) while exercising
all DeviceManager multi-device code paths.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import Field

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


class MockPyTorchMultiGPUToolInput(BaseToolInput):
    """Input for mock multi-GPU tool.

    Attributes:
        data (list[float]): 4-element float vector passed through both models.
    """

    data: list[float] = InputField(
        default=[1.0, 2.0, 3.0, 4.0],
        title="Data",
        description="Input data to pass through both models (4-element float vector)",
    )


class MockPyTorchMultiGPUToolConfig(GPUToolConfig):
    """Config for mock multi-GPU tool.

    Attributes:
        device (str): Device specification for 2 GPUs.
        hidden_size (int): Hidden layer size per model.
        memory_mb (int): GPU memory to allocate per model via buffer.
    """

    device: str = ConfigField(
        default="gpux2",
        title="Device",
        description="Device spec for 2 GPUs (gpux2, gpu:0,1)",
        include_in_key=False,
    )

    def cpu_warning(self) -> str | None:
        """A mock tool runs anywhere, so tests stay quiet."""
        return None

    hidden_size: int = ConfigField(
        default=128,
        title="Hidden Size",
        description="Hidden layer size per model (affects memory)",
        reload_on_change=True,
    )

    memory_mb: int = ConfigField(
        default=512,
        title="Memory (MB)",
        description="GPU memory to allocate per model via buffer tensor (MB)",
        reload_on_change=True,
    )


class MockPyTorchMultiGPUToolOutput(BaseToolOutput):
    """Output from mock multi-GPU tool.

    Attributes:
        result_model_a (list[float]): Output from model A (first GPU).
        result_model_b (list[float]): Output from model B (second GPU).
        devices_used (list[str]): Devices each model ran on.
    """

    result_model_a: list[float] = Field(title="Result Model A", description="Output from model A (first GPU)")

    result_model_b: list[float] = Field(title="Result Model B", description="Output from model B (second GPU)")

    devices_used: list[str] = Field(title="Devices Used", description="Devices each model ran on [device_a, device_b]")

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["json", "txt"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "json"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        path = Path(export_path).with_suffix(f".{file_format}")

        if file_format == "json":
            with open(path, "w") as f:
                json.dump(
                    {
                        "result_model_a": self.result_model_a,
                        "result_model_b": self.result_model_b,
                        "devices_used": self.devices_used,
                    },
                    f,
                    indent=2,
                )
        elif file_format == "txt":
            with open(path, "w") as f:
                f.write(f"Devices: {self.devices_used}\n")
                f.write(f"Result A: {self.result_model_a}\n")
                f.write(f"Result B: {self.result_model_b}\n")
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return MockPyTorchMultiGPUToolInput()


@tool(
    key="mock-pytorch-multi-gpu-tool-run",
    label="Mock PyTorch Multi-GPU Tool",
    category="testing",
    input_class=MockPyTorchMultiGPUToolInput,
    config_class=MockPyTorchMultiGPUToolConfig,
    output_class=MockPyTorchMultiGPUToolOutput,
    description="Minimal 2-GPU PyTorch tool for testing multi-device management",
    uses_gpu=True,
    device_count="2",
    example_input=example_input,
)
def run_mock_pytorch_multi_gpu_tool(
    inputs: MockPyTorchMultiGPUToolInput,
    config: MockPyTorchMultiGPUToolConfig,
    instance: Any = None,
) -> MockPyTorchMultiGPUToolOutput:
    """Run mock multi-GPU tool (two minimal models for fast testing)."""
    result = ToolInstance.dispatch(
        "mock_pytorch_multi_gpu_tool",
        {
            "data": inputs.data,
            "device": config.device,
            "hidden_size": config.hidden_size,
            "memory_mb": config.memory_mb,
            "seed": config.seed,
        },
        instance=instance,
        config=config,
    )

    return MockPyTorchMultiGPUToolOutput(**result)
