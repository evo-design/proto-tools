"""Test allocation, movement, and eviction with a two-GPU JAX mock.

A minimal 2-GPU JAX-pattern tool designed for testing multi-device
allocation, movement, and eviction with JAX behavior including model reload on
device change, no in-place .to().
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


class MockJAXMultiGPUToolInput(BaseToolInput):
    """Input for mock JAX multi-GPU tool.

    Attributes:
        data (list[float]): Input data to pass through both models.
    """

    data: list[float] = InputField(
        default=[1.0, 2.0, 3.0, 4.0],
        title="Data",
        description="Input data to pass through both models (any length)",
    )


class MockJAXMultiGPUToolConfig(GPUToolConfig):
    """Config for mock JAX multi-GPU tool.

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
        description="GPU memory to allocate per model via buffer array (MB)",
        reload_on_change=True,
    )


class MockJAXMultiGPUToolOutput(BaseToolOutput):
    """Output from mock JAX multi-GPU tool.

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
    return MockJAXMultiGPUToolInput()


@tool(
    key="mock-jax-multi-gpu-tool-run",
    label="Mock JAX Multi-GPU Tool",
    category="testing",
    input_class=MockJAXMultiGPUToolInput,
    config_class=MockJAXMultiGPUToolConfig,
    output_class=MockJAXMultiGPUToolOutput,
    description="Minimal 2-GPU JAX-pattern tool for testing multi-device management",
    uses_gpu=True,
    pin_visible_devices=True,
    device_count="2",
    example_input=example_input,
)
def run_mock_jax_multi_gpu_tool(
    inputs: MockJAXMultiGPUToolInput,
    config: MockJAXMultiGPUToolConfig,
    instance: Any = None,
) -> MockJAXMultiGPUToolOutput:
    """Run mock JAX multi-GPU tool (two minimal models with JAX semantics)."""
    seed = config.seed if config.seed is not None else config.get_random_int()
    result = ToolInstance.dispatch(
        "mock_jax_multi_gpu_tool",
        {
            "data": inputs.data,
            "device": config.device,
            "hidden_size": config.hidden_size,
            "memory_mb": config.memory_mb,
            "seed": seed,
        },
        instance=instance,
        config=config,
    )

    return MockJAXMultiGPUToolOutput(**result)
