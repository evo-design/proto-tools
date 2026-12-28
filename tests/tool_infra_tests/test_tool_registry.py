"""tests/tool_infra_tests/test_tool_registry.py.

Tests for ToolRegistry.
"""

import importlib.util
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, computed_field

from proto_tools.tools.tool_registry import (
    MAX_RETRIES,
    ToolRegistry,
    ToolSpec,
)
from proto_tools.utils import BaseConfig, ConfigField, GPUToolConfig, run_preprocess
from proto_tools.utils.tool_io import BaseToolInput
from tests.tool_infra_tests.test_export_functionality import MockToolOutputBase


# ── Mock data models ─────────────────────────────────────────────────────────
class MockToolInput(BaseToolInput):
    """Mock input for testing."""

    input_data: str = Field(description="Input data to process")


class MockToolConfig(BaseConfig):
    """Mock configuration for testing."""

    param1: str = ConfigField(title="Param 1", description="Parameter 1")
    param2: int = ConfigField(default=10, ge=0, title="Param 2", description="Parameter 2")


class MockGPUToolConfig(GPUToolConfig, MockToolConfig):
    """Mock configuration of a GPU tool."""


class MockToolOutput(MockToolOutputBase):
    """Mock output for testing."""

    result: str = Field(description="Result string")


class DispatchBackendConfig(GPUToolConfig):
    """Config with a device field and preprocess hook that backend dispatch should skip."""

    device: str = ConfigField(default="cuda", title="Device", description="Device request")

    def preprocess(self, inputs):
        raise AssertionError("dispatch backend should run before preprocess")


class DispatchBackendInput(BaseToolInput):
    """Backend input with a constraint used to test unchecked-copy revalidation."""

    input_data: str = Field(min_length=1, description="Non-empty backend input")


class AnotherMockToolInput(BaseToolInput):
    """Another mock input for testing."""

    sequences: list[str] = Field(description="Input sequences")


class AnotherMockToolConfig(BaseConfig):
    """Another mock configuration for testing."""

    threshold: float = ConfigField(default=0.5, ge=0.0, le=1.0, title="Threshold", description="Threshold")


class AnotherMockToolOutput(MockToolOutputBase):
    """Another mock output for testing."""

    processed_data: list[str] = Field(description="Processed data")
    count: int = Field(description="Data count")


@pytest.fixture
def clean_registry():
    """Fixture to provide a clean registry for each test."""
    # Save original registry
    original_registry = ToolRegistry._registry.copy()
    original_backend = ToolRegistry._dispatch_backend

    # Clear registry
    ToolRegistry._registry.clear()
    ToolRegistry.clear_dispatch_backend()

    yield ToolRegistry

    # Restore original registry
    ToolRegistry._registry = original_registry
    ToolRegistry._dispatch_backend = original_backend


def test_tool_registry_register_decorator(clean_registry):
    """Test basic tool registration using decorator."""

    @clean_registry.register(
        key="mock-tool",
        label="Mock Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Mock tool for testing",
    )
    def mock_tool(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
        return MockToolOutput(
            tool_id="mock-tool",
            execution_time=0.1,
            success=True,
            result=f"Processed {inputs.input_data} with {config.param1} and {config.param2}",
        )

    # Check that tool is registered
    assert "mock-tool" in clean_registry._registry

    # Check spec details
    spec = clean_registry.get("mock-tool")
    assert isinstance(spec, ToolSpec)
    assert spec.input_model == MockToolInput
    assert spec.config_model == MockToolConfig
    assert spec.description == "Mock tool for testing"
    assert spec.output_model == MockToolOutput


def test_tool_registry_source_file_uses_decorated_function(clean_registry):
    """Registered source files come from the decorated function."""

    @clean_registry.register(
        key="source-file-tool",
        label="Source File Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Source file lookup test",
    )
    def source_file_tool(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
        return MockToolOutput(tool_id="source-file-tool", execution_time=0.1, success=True, result=inputs.input_data)

    spec = clean_registry.get("source-file-tool")
    assert spec.source_file == Path(source_file_tool.__wrapped__.__code__.co_filename)


def test_tool_registry_prevent_duplicate_registration(clean_registry):
    """Test that duplicate registration raises error."""

    @clean_registry.register(
        key="duplicate-tool",
        label="Duplicate Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="First registration",
    )
    def first_tool(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
        return MockToolOutput(tool_id="duplicate-tool", execution_time=0.1, success=True, result="first")

    # Attempt to register with same key should fail
    with pytest.raises(ValueError, match=r"(?i)already registered"):

        @clean_registry.register(
            key="duplicate-tool",  # Same key
            label="Duplicate Tool 2",
            category="test",
            input_class=AnotherMockToolInput,
            config_class=AnotherMockToolConfig,
            output_class=AnotherMockToolOutput,
            description="Second registration",
        )
        def second_tool(inputs: AnotherMockToolInput, config: AnotherMockToolConfig) -> AnotherMockToolOutput:
            return AnotherMockToolOutput(
                tool_id="duplicate-tool",
                execution_time=0.1,
                success=True,
                processed_data=inputs.sequences,
                count=len(inputs.sequences),
            )


def test_tool_registry_list_all(clean_registry):
    """Test listing all registered tools."""

    @clean_registry.register(
        key="tool-1",
        label="Tool 1",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool 1",
    )
    def tool_1(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
        return MockToolOutput(
            tool_id="tool-1",
            execution_time=0.1,
            success=True,
            result=f"tool1: {inputs.input_data}",
        )

    @clean_registry.register(
        key="tool-2",
        label="Tool 2",
        category="test",
        input_class=AnotherMockToolInput,
        config_class=AnotherMockToolConfig,
        output_class=AnotherMockToolOutput,
        description="Tool 2",
    )
    def tool_2(inputs: AnotherMockToolInput, config: AnotherMockToolConfig) -> AnotherMockToolOutput:
        return AnotherMockToolOutput(
            tool_id="tool-2",
            execution_time=10.0,
            success=True,
            processed_data=inputs.sequences,
            count=len(inputs.sequences),
        )

    all_tools = clean_registry.list_all()

    assert len(all_tools) == 2
    assert "tool-1" in {spec.key for spec in all_tools}
    assert "tool-2" in {spec.key for spec in all_tools}

    # Convert to dict for easy access
    tools_dict = {spec.key: spec for spec in all_tools}

    # Check tool-1 metadata
    tool1_spec = tools_dict["tool-1"]
    assert tool1_spec.description == "Tool 1"
    # Verify config_model can generate JSON schema
    assert tool1_spec.config_model is not None
    schema = tool1_spec.config_model.model_json_schema()
    assert isinstance(schema, dict)
    assert "properties" in schema

    # Check tool-2 metadata
    tool2_spec = tools_dict["tool-2"]
    assert tool2_spec.description == "Tool 2"


def test_tool_registry_schema_methods(clean_registry):
    """All schema query methods (input, config, output, combined) return valid JSON schemas."""

    @clean_registry.register(
        key="schema-tool",
        label="Schema Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Schema tool",
    )
    def schema_tool(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
        return MockToolOutput(
            tool_id="schema-tool",
            execution_time=0.1,
            success=True,
            result=f"ok: {inputs.input_data}",
        )

    # get_config_schema
    config_schema = clean_registry.get_config_schema("schema-tool")
    assert "properties" in config_schema
    assert config_schema["properties"]["param1"]["type"] == "string"
    assert config_schema["properties"]["param2"]["type"] == "integer"
    assert config_schema["properties"]["param2"]["default"] == 10
    assert config_schema["properties"]["param2"]["minimum"] == 0

    # get_input_schema
    input_schema = clean_registry.get_input_schema("schema-tool")
    assert "properties" in input_schema
    assert input_schema["properties"]["input_data"]["type"] == "string"

    # get_schemas (combined)
    schemas = clean_registry.get_schemas("schema-tool")
    assert set(schemas.keys()) == {"inputs", "config", "output"}
    assert "properties" in schemas["inputs"]
    assert "properties" in schemas["config"]
    assert "properties" in schemas["output"]


def test_tool_registry_get_unknown_tool(clean_registry):
    """Test that getting unknown tool raises error."""
    with pytest.raises(ValueError, match="non-existent-tool"):
        clean_registry.get("non-existent-tool")


def test_tool_registry_decorator_populates_metadata(clean_registry):
    """Test that decorator automatically populates metadata fields."""

    @clean_registry.register(
        key="metadata-tool",
        label="Metadata Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool that tests metadata population",
    )
    def metadata_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        # Tool function doesn't need to set metadata fields
        time.sleep(0.1)
        return MockToolOutput(result=f"Processed {inputs.input_data}")

    # Get the registered function and call it
    spec = clean_registry.get("metadata-tool")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="value1", param2=5)

    result = spec.function(inputs, config)

    # Verify metadata was populated by decorator
    assert result.tool_id == "metadata-tool", "Tool ID should be populated by decorator"
    assert result.execution_time is not None, "Execution time should be populated by decorator"
    assert result.execution_time > 0.0, "Execution time should be positive for successful execution"
    assert result.success is True, "Success should be True"
    assert result.timestamp is not None, "Timestamp should be populated by decorator"
    assert result.result == "Processed test"


def test_dispatch_backend_short_circuits_before_local_execution(clean_registry):
    """A configured backend can route calls before device validation, preprocess, or local execution."""

    @clean_registry.register(
        key="backend-tool",
        label="Backend Tool",
        category="test",
        input_class=MockToolInput,
        config_class=DispatchBackendConfig,
        output_class=MockToolOutput,
        description="Tool dispatched by backend",
        uses_gpu=True,
    )
    def backend_tool(inputs: MockToolInput, config: DispatchBackendConfig, instance=None) -> MockToolOutput:
        raise AssertionError("local function should not run when backend handles the call")

    calls = []

    def backend(key: str, inputs: BaseToolInput, config: BaseConfig) -> MockToolOutput | None:
        calls.append((key, inputs, config))
        return MockToolOutput(result="from backend")

    clean_registry.configure_dispatch_backend(backend)
    spec = clean_registry.get("backend-tool")
    result = spec.function(MockToolInput(input_data="test"), DispatchBackendConfig(device="cuda"))

    assert calls and calls[0][0] == "backend-tool"
    assert isinstance(calls[0][1], MockToolInput)
    assert isinstance(calls[0][2], DispatchBackendConfig)
    assert result.tool_id == "backend-tool"
    assert result.success is True
    assert result.execution_time is not None
    assert result.result == "from backend"


def test_dispatch_backend_revalidates_unchecked_model_copies(clean_registry):
    """Invalid ``model_copy`` updates are rejected before an external backend sees them."""

    @clean_registry.register(
        key="backend-validation",
        label="Backend Validation",
        category="test",
        input_class=DispatchBackendInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool whose backend boundary revalidates models",
    )
    def backend_validation_tool(inputs: DispatchBackendInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise AssertionError("local function should not run when backend handles the call")

    calls = []

    def backend(key: str, inputs: BaseToolInput, config: BaseConfig) -> MockToolOutput:
        calls.append((key, inputs, config))
        return MockToolOutput(result="from backend")

    clean_registry.configure_dispatch_backend(backend)
    spec = clean_registry.get("backend-validation")
    valid_input = DispatchBackendInput(input_data="test")
    valid_config = MockToolConfig(param1="value")

    with pytest.raises(ValidationError, match="input_data"):
        spec.function(valid_input.model_copy(update={"input_data": ""}), valid_config)
    with pytest.raises(ValidationError, match="param2"):
        spec.function(valid_input, valid_config.model_copy(update={"param2": -1}))

    assert calls == []


def test_dispatch_backend_revalidates_unchecked_expected_subclass(clean_registry):
    """An accepted schema subclass cannot bypass boundary validation with ``model_copy``."""

    class SpecializedBackendInput(DispatchBackendInput):
        label: str = Field(default="specialized", min_length=1, description="Subclass label")

    @clean_registry.register(
        key="backend-subclass-validation",
        label="Backend Subclass Validation",
        category="test",
        input_class=DispatchBackendInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool whose accepted input subclasses are revalidated",
    )
    def backend_subclass_tool(inputs: DispatchBackendInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise AssertionError("local function should not run when backend handles the call")

    calls = []

    def backend(key: str, inputs: BaseToolInput, config: BaseConfig) -> MockToolOutput:
        calls.append((key, inputs, config))
        return MockToolOutput(result="from backend")

    clean_registry.configure_dispatch_backend(backend)
    invalid = SpecializedBackendInput(input_data="valid").model_copy(update={"label": ""})

    with pytest.raises(ValidationError, match="label"):
        clean_registry.get("backend-subclass-validation").function(invalid, MockToolConfig(param1="value"))

    assert calls == []


def test_dispatch_boundary_preserves_nested_private_state_and_identity(clean_registry):
    """Validation does not rebuild unchanged nested entities with runtime private provenance."""
    from proto_tools.entities.complex import Chain

    class ChainBoundaryInput(BaseToolInput):
        chain: Chain = Field(description="Chain whose inferred entity-type provenance must survive")

    @clean_registry.register(
        key="backend-private-state",
        label="Backend Private State",
        category="test",
        input_class=ChainBoundaryInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool used to verify nested Pydantic runtime state",
    )
    def backend_private_state_tool(inputs: ChainBoundaryInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise AssertionError("local function should not run when backend handles the call")

    captured = []

    def backend(key: str, inputs: BaseToolInput, config: BaseConfig) -> MockToolOutput:
        captured.append(inputs)
        return MockToolOutput(result="from backend")

    chain = Chain(sequence="ACGT")
    assert chain.entity_type_inferred is True
    inputs = ChainBoundaryInput(chain=chain)
    clean_registry.configure_dispatch_backend(backend)

    clean_registry.get("backend-private-state").function(inputs, MockToolConfig(param1="value"))

    assert captured[0] is inputs
    assert captured[0].chain is chain
    assert captured[0].chain.entity_type_inferred is True


def test_dispatch_backend_configured_state(clean_registry):
    assert clean_registry.dispatch_backend_configured() is False

    def backend(key, inputs, config):
        return None

    clean_registry.configure_dispatch_backend(backend)

    assert clean_registry.dispatch_backend_configured() is True

    clean_registry.clear_dispatch_backend()

    assert clean_registry.dispatch_backend_configured() is False


def test_dispatch_backend_none_falls_through_to_local_execution(clean_registry):
    """Returning ``None`` from the backend leaves normal local execution unchanged."""

    @clean_registry.register(
        key="backend-fallthrough",
        label="Backend Fallthrough",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool not handled by backend",
    )
    def fallthrough_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        return MockToolOutput(result=f"local {inputs.input_data} {config.param1}")

    calls = []

    def backend(key: str, inputs: BaseToolInput, config: BaseConfig) -> None:
        calls.append((key, inputs, config))

    clean_registry.configure_dispatch_backend(backend)
    spec = clean_registry.get("backend-fallthrough")
    result = spec.function(MockToolInput(input_data="test"), MockToolConfig(param1="value"))

    assert calls and calls[0][0] == "backend-fallthrough"
    assert result.result == "local test value"


def test_dispatch_backend_error_uses_capture_policy(clean_registry, capture_errors):
    """Backend exceptions use the same capture-vs-raise policy as local tool failures."""

    @clean_registry.register(
        key="backend-error",
        label="Backend Error",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool with backend failure",
    )
    def backend_error_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise AssertionError("local function should not run after backend error")

    def backend(key: str, inputs: BaseToolInput, config: BaseConfig) -> None:
        del key, inputs, config
        raise RuntimeError("backend unavailable")

    clean_registry.configure_dispatch_backend(backend)
    spec = clean_registry.get("backend-error")
    result = spec.function(MockToolInput(input_data="test"), MockToolConfig(param1="value"))

    assert result.tool_id == "backend-error"
    assert result.success is False
    assert result.execution_time is not None
    assert any("backend unavailable" in error for error in result.errors)


def test_dispatch_backend_rejects_invalid_output_type(clean_registry):
    """Backend implementations must return ``BaseToolOutput`` or ``None``."""

    @clean_registry.register(
        key="backend-bad-output",
        label="Backend Bad Output",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool with bad backend output",
    )
    def backend_bad_output_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise AssertionError("local function should not run after backend handles the call")

    def backend(key: str, inputs: BaseToolInput, config: BaseConfig) -> dict[str, str]:
        del key, inputs, config
        return {"result": "not a BaseToolOutput"}

    clean_registry.configure_dispatch_backend(backend)
    spec = clean_registry.get("backend-bad-output")

    with pytest.raises(TypeError, match="expected BaseToolOutput or None"):
        spec.function(MockToolInput(input_data="test"), MockToolConfig(param1="value"))


def test_tool_registry_decorator_raises_by_default(clean_registry):
    """By default the wrapper re-raises exceptions to the caller."""

    @clean_registry.register(
        key="failing-tool",
        label="Failing Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool that raises an exception",
    )
    def failing_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise ValueError("Something went wrong!")

    spec = clean_registry.get("failing-tool")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="value1", param2=5)

    with pytest.raises(ValueError, match="Something went wrong!"):
        spec.function(inputs, config)


def test_tool_registry_decorator_captures_under_env_var(clean_registry, capture_errors):
    """With PROTO_CAPTURE_ERRORS=1, the wrapper packs exceptions into success=False output."""

    @clean_registry.register(
        key="failing-tool",
        label="Failing Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool that raises an exception",
    )
    def failing_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise ValueError("Something went wrong!")

    spec = clean_registry.get("failing-tool")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="value1", param2=5)

    result = spec.function(inputs, config)

    assert result.tool_id == "failing-tool"
    assert result.execution_time is not None
    assert result.success is False
    assert result.timestamp is not None
    assert len(result.errors) == 2
    assert "Something went wrong!" in result.errors[0]


def test_missing_asset_error_always_raises(clean_registry, capture_errors):
    """MissingAssetError raises even when the env var enables capture."""
    from proto_tools.utils.tool_io import MissingAssetError

    @clean_registry.register(
        key="missing-asset-tool",
        label="Missing Asset Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool that signals an unprovisioned asset",
    )
    def missing_asset_tool(inputs, config, instance=None):
        raise MissingAssetError(toolkit="fake-toolkit", asset_kind="weights")

    spec = clean_registry.get("missing-asset-tool")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="v")

    # MissingAssetError must still raise even with capture_errors fixture set, so the conftest skip hook works.
    with pytest.raises(MissingAssetError):
        spec.function(inputs, config)


def test_tool_registry_decorator_captures_warnings(clean_registry):
    """Test that decorator captures warnings during execution."""
    import warnings

    @clean_registry.register(
        key="warning-tool",
        label="Warning Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool that generates warnings",
    )
    def warning_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        warnings.warn("This is a warning!", stacklevel=2)
        return MockToolOutput(result="Done")

    # Get the registered function and call it
    spec = clean_registry.get("warning-tool")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="value1", param2=5)

    result = spec.function(inputs, config)

    # Verify warning was captured
    assert result.success is True
    assert len(result.warnings) >= 1
    assert any("This is a warning!" in w for w in result.warnings)


def test_tool_output_error_access_raises_exception(clean_registry, capture_errors):
    """Test that accessing unset fields on failed output raises ToolExecutionError."""
    from proto_tools.utils.tool_io import ToolExecutionError

    @clean_registry.register(
        key="error-access-tool",
        label="Error Access Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool that fails and tests error access",
    )
    def error_access_tool(inputs: MockToolInput, config: MockToolConfig, instance=None) -> MockToolOutput:
        raise RuntimeError("Tool execution failed")

    # Capture mode is needed to obtain a success=False output that __getattr__ inspects.
    spec = clean_registry.get("error-access-tool")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="value1", param2=5)

    result = spec.function(inputs, config)

    # Verify output indicates failure
    assert result.success is False, "Success should be False for failed execution"

    # Trying to access 'result' field should raise ToolExecutionError
    with pytest.raises(ToolExecutionError, match="Tool execution failed"):
        _ = result.result

    # Attempting to access standard fields should not raise ToolExecutionError
    assert result.tool_id is not None
    assert result.execution_time is not None
    assert result.timestamp is not None
    assert len(result.warnings) == 0
    assert len(result.errors) == 2
    assert result.errors[0] == "RuntimeError: Tool execution failed"


def test_tool_registry_list_gpu_tools(clean_registry):
    """Test list_gpu_tools returns only GPU tools."""

    @clean_registry.register(
        key="gpu-1",
        label="GPU 1",
        category="test",
        input_class=MockToolInput,
        config_class=MockGPUToolConfig,
        output_class=MockToolOutput,
        description="GPU 1",
        uses_gpu=True,
    )
    def gpu_1(inputs, config):
        return MockToolOutput(result="ok")

    @clean_registry.register(
        key="cpu-1",
        label="CPU 1",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="CPU 1",
    )
    def cpu_1(inputs, config):
        return MockToolOutput(result="ok")

    @clean_registry.register(
        key="gpu-2",
        label="GPU 2",
        category="test",
        input_class=MockToolInput,
        config_class=MockGPUToolConfig,
        output_class=MockToolOutput,
        description="GPU 2",
        uses_gpu=True,
    )
    def gpu_2(inputs, config):
        return MockToolOutput(result="ok")

    gpu_tools = clean_registry.list_gpu_tools()
    cpu_tools = clean_registry.list_cpu_tools()

    assert len(gpu_tools) == 2
    assert len(cpu_tools) == 1
    assert {s.key for s in gpu_tools} == {"gpu-1", "gpu-2"}
    assert {s.key for s in cpu_tools} == {"cpu-1"}


def test_tool_registry_list_in_process_tools(clean_registry, tmp_path):
    """list_in_process_tools returns tools with no GPU and no standalone env."""

    @clean_registry.register(
        key="gpu-tool",
        label="GPU Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockGPUToolConfig,
        output_class=MockToolOutput,
        description="gpu",
        uses_gpu=True,
    )
    def _gpu_tool(inputs, config):
        return MockToolOutput(result="ok")

    @clean_registry.register(
        key="cpu-inline",
        label="CPU Inline",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="cpu, in-process",
    )
    def _cpu_inline(inputs, config):
        return MockToolOutput(result="ok")

    @clean_registry.register(
        key="cpu-standalone",
        label="CPU Standalone",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="cpu, isolated worker env",
    )
    def _cpu_standalone(inputs, config):
        return MockToolOutput(result="ok")

    # Simulate a standalone/ directory next to the third tool's source file.
    fake_dir = tmp_path / "cpu_standalone"
    fake_dir.mkdir()
    (fake_dir / "standalone").mkdir()
    spec_standalone = clean_registry.get("cpu-standalone")
    spec_standalone.source_file = fake_dir / "cpu_standalone.py"

    in_process = clean_registry.list_in_process_tools()
    assert {spec.key for spec in in_process} == {"cpu-inline"}

    assert clean_registry.get("cpu-inline").in_process is True
    assert clean_registry.get("gpu-tool").in_process is False
    assert spec_standalone.in_process is False


def _tool_defined_in(path: Path) -> Any:
    """A tool function whose source file is *path*, which is how the registry finds its toolkit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    source = "def tool(inputs, config, instance=None):\n    return MockToolOutput(result='ok')\n"
    path.write_text(source)
    namespace: dict[str, Any] = {"MockToolOutput": MockToolOutput}
    exec(compile(source, str(path), "exec"), namespace)  # noqa: S102 -- the fixture module written above
    return namespace["tool"]


def _register_mock(registry: Any, key: str, func: Any, **kwargs: Any) -> None:
    registry.register(
        key=key,
        label=key,
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description=key,
        **kwargs,
    )(func)


@pytest.fixture
def toolkit_with_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A packaged-looking toolkit directory with a standalone/ environment."""
    monkeypatch.setattr("proto_tools.tools.tool_registry._is_packaged_toolkit_dir", lambda _: True)
    (tmp_path / "toolkit" / "standalone").mkdir(parents=True)
    return tmp_path / "toolkit"


def test_declared_in_process_tool_skips_its_siblings_environment(clean_registry, toolkit_with_env):
    """A tool declaring in_process shares the directory's env without using it; its sibling still does."""
    _register_mock(clean_registry, "http-tool", _tool_defined_in(toolkit_with_env / "http_tool.py"), in_process=True)
    _register_mock(clean_registry, "env-tool", _tool_defined_in(toolkit_with_env / "env_tool.py"))

    declared, sibling = clean_registry.get("http-tool"), clean_registry.get("env-tool")
    assert (declared.in_process, declared.has_standalone_env) == (True, False)
    assert (sibling.in_process, sibling.has_standalone_env) == (False, True)


@pytest.mark.parametrize(
    ("in_env_dir", "extra", "match"),
    [
        (False, {}, "redundant without a standalone/ directory"),
        (True, {"uses_gpu": True}, "contradicts uses_gpu=True"),
    ],
    ids=["no-standalone", "uses-gpu"],
)
def test_declared_in_process_is_rejected_where_it_changes_nothing_or_needs_a_gpu(
    clean_registry, toolkit_with_env, tmp_path, in_env_dir, extra, match
):
    """in_process=True is accepted only where derivation says False because of a sibling's env."""
    folder = toolkit_with_env if in_env_dir else tmp_path / "plain_toolkit"
    with pytest.raises(ValueError, match=match):
        _register_mock(clean_registry, "bad-tool", _tool_defined_in(folder / "bad_tool.py"), in_process=True, **extra)


def _register_and_run(registry, key, func):
    """Register a tool with mock types and run it with default inputs."""
    registry.register(
        key=key,
        label=key,
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description=key,
    )(func)
    spec = registry.get(key)
    return spec.function(MockToolInput(input_data="test"), MockToolConfig(param1="v"))


@pytest.fixture
def fast_retry(monkeypatch):
    """Zero out retry delay for tests."""
    import proto_tools.tools.tool_registry as reg_module

    monkeypatch.setattr(reg_module, "RETRY_DELAY", 0.01)


def test_retryable_error_succeeds_after_retries(clean_registry, fast_retry):
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ConnectionError("Connection refused")
        return MockToolOutput(result="success")

    result = _register_and_run(clean_registry, "retry-succeed", tool)
    assert result.success is True
    assert result.result == "success"
    assert call_count == 3


def test_requests_connection_error_is_retried(clean_registry, fast_retry):
    """Regression: requests.exceptions.ConnectionError doesn't subclass the builtin one this tuple named.

    A tool raising it via `requests` was never retried here.
    """
    import requests

    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise requests.exceptions.ConnectionError("Connection aborted.")
        return MockToolOutput(result="success")

    result = _register_and_run(clean_registry, "retry-requests-connection-error", tool)
    assert result.success is True
    assert result.result == "success"
    assert call_count == 3


def test_retries_exhaust_raises_by_default(clean_registry, fast_retry):
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        raise ConnectionError("connection refused")

    with pytest.raises(ConnectionError, match="connection refused"):
        _register_and_run(clean_registry, "retry-exhaust", tool)
    assert call_count == 1 + MAX_RETRIES


def test_retries_exhaust_captured_under_env_var(clean_registry, fast_retry, capture_errors):
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        raise ConnectionError("connection refused")

    result = _register_and_run(clean_registry, "retry-exhaust-captured", tool)
    assert result.success is False
    assert call_count == 1 + MAX_RETRIES
    assert "connection refused" in result.errors[0]
    assert "ConnectionError" in result.errors[1]
    assert "NoneType: None" not in result.errors[1]


def test_timeout_error_not_retried(clean_registry, fast_retry):
    """TimeoutError from ToolInstance/PersistentWorker raises immediately without retry."""
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        raise TimeoutError("worker timed out after 300s")

    with pytest.raises(TimeoutError, match="worker timed out"):
        _register_and_run(clean_registry, "timeout-no-retry", tool)
    assert call_count == 1


def test_gpu_acquisition_error_not_retried_under_default_mode(clean_registry, fast_retry, monkeypatch):
    """The same error fails fast under Default compute mode, where it signals a real fault."""
    import proto_tools.utils.device as device_module

    monkeypatch.setattr(device_module, "is_exclusive_process_mode", lambda: False)
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        raise RuntimeError("Unable to initialize backend 'cuda': No visible GPU devices.")

    with pytest.raises(RuntimeError, match="No visible GPU devices"):
        _register_and_run(clean_registry, "gpu-acq-no-retry-default", tool)
    assert call_count == 1


def test_gpu_acquisition_error_exhausts_under_exclusive_process(clean_registry, fast_retry, monkeypatch):
    """A persistent GPU-acquisition failure raises after exhausting the separate retry budget."""
    import proto_tools.utils.device as device_module

    monkeypatch.setattr(device_module, "is_exclusive_process_mode", lambda: True)
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        raise RuntimeError("failed call to cuInit: UNKNOWN ERROR (303)")

    with pytest.raises(RuntimeError, match="cuInit"):
        _register_and_run(clean_registry, "gpu-acq-exhaust", tool)
    assert call_count == 1 + MAX_RETRIES


@pytest.mark.parametrize("exclusive", [True, False], ids=["exclusive_process", "default_mode"])
@pytest.mark.parametrize(
    "error_message",
    [
        "CUDA-capable device(s) is/are busy or unavailable",
        "failed call to cuInit: CUDA_ERROR_DEVICE_UNAVAILABLE: CUDA-capable device(s) is/are busy or unavailable",
        "Unable to initialize backend 'cuda': Backend 'cuda' is not in the list of known backends: ['cpu', 'tpu', 'proxy']. (set JAX_PLATFORMS='' to automatically choose an available backend)",
    ],
)
def test_busy_or_missing_cuda_device_retried_only_under_exclusive_process(
    clean_registry, monkeypatch, error_message, exclusive
):
    """A busy or missing CUDA device gets the 2/4/8 s Exclusive_Process retry, and fails fast under Default mode."""
    import proto_tools.tools.tool_registry as reg_module
    import proto_tools.utils.device as device_module

    monkeypatch.setattr(device_module, "is_exclusive_process_mode", lambda: exclusive)
    delays: list[float] = []
    monkeypatch.setattr(reg_module.time, "sleep", delays.append)
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        raise RuntimeError(error_message)

    with pytest.raises(RuntimeError, match=re.escape(error_message)):
        _register_and_run(clean_registry, "gpu-acq-busy-or-missing", tool)
    assert delays == ([2.0, 4.0, 8.0] if exclusive else [])
    assert call_count == 1 + len(delays)


def test_gpu_acquisition_error_in_subprocess_stderr_retried(clean_registry, fast_retry, monkeypatch):
    """One-shot CalledProcessError carries the cuInit text in stderr (not str(exc)); still retried."""
    import subprocess

    import proto_tools.utils.device as device_module

    monkeypatch.setattr(device_module, "is_exclusive_process_mode", lambda: True)
    call_count = 0

    def tool(inputs, config, instance=None):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise subprocess.CalledProcessError(1, ["python", "inference.py"], stderr="boom: No visible GPU devices.")
        return MockToolOutput(result="success")

    result = _register_and_run(clean_registry, "gpu-acq-stderr", tool)
    assert result.success is True
    assert call_count == 3


# ── Device count validation ──────────────────────────────────────────────────


class MockConfigWithDevice(BaseConfig):
    """Mock config with device field for testing device validation."""

    device: str = ConfigField(default="cpu", title="Device", description="Device to use")


class MockGPUConfigWithDevice(GPUToolConfig, MockConfigWithDevice):
    """The same config for ``uses_gpu=True`` registrations."""


def test_tool_registry_under_allocation_raises_error(clean_registry):
    """Test that under-allocation raises ValueError."""

    @clean_registry.register(
        key="under-alloc-tool",
        label="Under Allocation Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockGPUConfigWithDevice,
        output_class=MockToolOutput,
        description="Tool requiring 2 devices",
        uses_gpu=True,
        device_count="2",
    )
    def under_alloc_tool(inputs: MockToolInput, config: MockGPUConfigWithDevice, instance=None) -> MockToolOutput:
        return MockToolOutput(result="ok")

    spec = clean_registry.get("under-alloc-tool")
    inputs = MockToolInput(input_data="test")
    config = MockGPUConfigWithDevice(device="cuda:0")  # Only 1 device

    # Should raise ValueError for under-allocation
    with pytest.raises(ValueError, match="requires at least 2"):
        spec.function(inputs, config)


def test_tool_registry_over_allocation_logs_warning(clean_registry, caplog):
    """Test that over-allocation logs a warning but succeeds."""
    import logging

    @clean_registry.register(
        key="over-alloc-tool",
        label="Over Allocation Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockGPUConfigWithDevice,
        output_class=MockToolOutput,
        description="Tool requiring 1 device",
        uses_gpu=True,
        device_count="1",
    )
    def over_alloc_tool(inputs: MockToolInput, config: MockGPUConfigWithDevice, instance=None) -> MockToolOutput:
        return MockToolOutput(result="ok")

    spec = clean_registry.get("over-alloc-tool")
    inputs = MockToolInput(input_data="test")
    config = MockGPUConfigWithDevice(device="cuda:0,1")  # 2 devices for tool that needs 1

    with caplog.at_level(logging.WARNING):
        result = spec.function(inputs, config)

    # Should succeed despite over-allocation
    assert result.success is True

    # Should log a warning
    assert "requires at most 1 device(s), but 2 requested" in caplog.text


def test_tool_registry_range_device_count_validation_passes(clean_registry):
    """Test that range device count validation passes when within range."""

    @clean_registry.register(
        key="range-count-tool",
        label="Range Count Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockConfigWithDevice,
        output_class=MockToolOutput,
        description="Tool supporting 1-2 devices",
        device_count="1-2",
    )
    def range_count_tool(inputs: MockToolInput, config: MockConfigWithDevice, instance=None) -> MockToolOutput:
        return MockToolOutput(result="ok")

    spec = clean_registry.get("range-count-tool")
    inputs = MockToolInput(input_data="test")

    # Test with 1 device (min)
    config1 = MockConfigWithDevice(device="cuda:0")
    result1 = spec.function(inputs, config1)
    assert result1.success is True

    # Test with 2 devices (max)
    config2 = MockConfigWithDevice(device="cuda:0,1")
    result2 = spec.function(inputs, config2)
    assert result2.success is True


def test_tool_registry_open_ended_device_count_validation_passes(clean_registry):
    """Test that open-ended device count validation passes."""

    @clean_registry.register(
        key="open-ended-tool",
        label="Open Ended Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockConfigWithDevice,
        output_class=MockToolOutput,
        description="Tool supporting >=1 devices",
        device_count=">=1",
    )
    def open_ended_tool(inputs: MockToolInput, config: MockConfigWithDevice, instance=None) -> MockToolOutput:
        return MockToolOutput(result="ok")

    spec = clean_registry.get("open-ended-tool")
    inputs = MockToolInput(input_data="test")

    # Test with 1 device
    config1 = MockConfigWithDevice(device="cuda:0")
    result1 = spec.function(inputs, config1)
    assert result1.success is True

    # Test with 3 devices (auto-allocate)
    config3 = MockConfigWithDevice(device="cudax3")
    result3 = spec.function(inputs, config3)
    assert result3.success is True


# ── Iterable dedup in @tool wrapper ──────────────────────────────────────────


class MockIterableInput(BaseToolInput):
    """Input with an iterable field for dedup tests."""

    items: list[str] = Field(description="Items to process")


class MockIterableOutput(MockToolOutputBase):
    """Output with an iterable field for dedup tests."""

    results: list[str] = Field(description="Processed results")


class MockIterableBoundaryConfig(MockToolConfig):
    """Iterable config with a runtime-only field that does not affect cache identity."""

    batch_size: int = ConfigField(
        default=1,
        ge=1,
        include_in_key=False,
        title="Batch Size",
        description="Items processed per internal batch",
    )


def _register_cacheable_iterable(registry, key, func):
    """Helper to register a cacheable iterable tool."""
    registry.register(
        key=key,
        label=key,
        category="test",
        input_class=MockIterableInput,
        config_class=MockToolConfig,
        output_class=MockIterableOutput,
        description=key,
        iterable_input_fields=["items"],
        iterable_output_field="results",
        max_chunk_size=None,
        cacheable=True,
    )(func)
    return registry.get(key)


@pytest.mark.parametrize(
    "items, expected_dispatched, expected_results",
    [
        # Mixed duplicates: dedup to 3 unique, expand back to 5
        (["a", "b", "a", "c", "b"], ["a", "b", "c"], ["out_a", "out_b", "out_a", "out_c", "out_b"]),
        # All unique: pass through unchanged
        (["a", "b", "c"], ["a", "b", "c"], ["out_a", "out_b", "out_c"]),
        # Single item: skip dedup entirely
        (["only"], ["only"], ["out_only"]),
        # All duplicates: reduce to 1, expand back to 4
        (["x", "x", "x", "x"], ["x"], ["out_x", "out_x", "out_x", "out_x"]),
    ],
    ids=["mixed-dupes", "all-unique", "single-item", "all-dupes"],
)
def test_tool_wrapper_dedup_iterable_items(clean_registry, items, expected_dispatched, expected_results):
    """@tool should dedup cacheable iterable items and expand results back."""
    received_items = []

    def run_tool(inputs, config=None, instance=None):
        received_items.extend(inputs.items)
        return MockIterableOutput(results=[f"out_{x}" for x in inputs.items])

    # Each parametrize case needs a unique key to avoid duplicate registration
    key = f"dedup-{'-'.join(items[:2])}-{len(items)}"
    spec = _register_cacheable_iterable(clean_registry, key, run_tool)
    result = spec.function(MockIterableInput(items=items), MockToolConfig(param1="v"))

    assert received_items == expected_dispatched
    assert result.results == expected_results
    assert result.success is True


def test_tool_wrapper_dedup_skipped_without_cacheable(clean_registry):
    """Non-cacheable iterable tools should not dedup identical inputs."""
    received_items = []

    @clean_registry.register(
        key="no-cache-test",
        label="No Cache Test",
        category="test",
        input_class=MockIterableInput,
        config_class=MockToolConfig,
        output_class=MockIterableOutput,
        description="Non-cacheable iterable tool",
        iterable_input_fields=["items"],
        iterable_output_field="results",
        max_chunk_size=None,
        cacheable=False,
    )
    def run_no_cache(inputs, config=None, instance=None):
        received_items.extend(inputs.items)
        return MockIterableOutput(
            results=[f"out_{x}" for x in inputs.items],
        )

    spec = clean_registry.get("no-cache-test")
    inputs = MockIterableInput(items=["a", "a", "a"])
    config = MockToolConfig(param1="v")

    result = spec.function(inputs, config)

    # All 3 identical items should be passed through (no dedup)
    assert len(received_items) == 3
    assert received_items == ["a", "a", "a"]
    assert result.results == ["out_a", "out_a", "out_a"]


# ── Cacheable flow through @tool wrapper ──────────────────────────────────────


@pytest.fixture
def _setup_cache():
    """Set up cache in contextvar before each test, clear after."""
    from proto_tools.utils.tool_cache import ToolCache, _program_tool_cache

    cache = ToolCache()
    _program_tool_cache.set(cache)
    yield cache
    _program_tool_cache.set(None)


def test_cacheable_iterable_full_hit_skips_dispatch(clean_registry, _setup_cache):
    """Cacheable iterable tool returns cached results without calling func."""
    call_count = 0

    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += len(inputs.items)
        return MockIterableOutput(
            results=[f"out_{x}" for x in inputs.items],
        )

    spec = _register_cacheable_iterable(clean_registry, "cache-hit-iter", run_tool)
    config = MockToolConfig(param1="v")

    # First call: all miss
    result1 = spec.function(MockIterableInput(items=["a", "b"]), config)
    assert call_count == 2
    assert result1.results == ["out_a", "out_b"]

    # Second call: all cached, func should NOT be called again
    result2 = spec.function(MockIterableInput(items=["a", "b"]), config)
    assert call_count == 2  # unchanged
    assert result2.results == ["out_a", "out_b"]
    assert result2.execution_time == 0.0  # full cache hit


def test_cacheable_iterable_full_hit_revalidates_unchecked_config(clean_registry, _setup_cache):
    """A full cache hit cannot hide invalid data introduced by unchecked ``model_copy``."""
    call_count = 0

    @clean_registry.register(
        key="cache-hit-boundary-validation",
        label="Cache Hit Boundary Validation",
        category="test",
        input_class=MockIterableInput,
        config_class=MockIterableBoundaryConfig,
        output_class=MockIterableOutput,
        description="Iterable cache boundary validation test",
        iterable_input_fields=["items"],
        iterable_output_field="results",
        max_chunk_size=1,
        cacheable=True,
    )
    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += 1
        return MockIterableOutput(results=[f"out_{item}" for item in inputs.items])

    spec = clean_registry.get("cache-hit-boundary-validation")
    inputs = MockIterableInput(items=["a"])
    config = MockIterableBoundaryConfig(param1="v", batch_size=1)

    assert spec.function(inputs, config).results == ["out_a"]
    assert call_count == 1

    invalid_config = config.model_copy(update={"batch_size": 0})
    with pytest.raises(ValidationError, match="batch_size"):
        spec.function(inputs, invalid_config)

    assert call_count == 1


def test_cacheable_iterable_partial_hit(clean_registry, _setup_cache):
    """Cacheable iterable tool dispatches only uncached items."""
    call_count = 0

    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += len(inputs.items)
        return MockIterableOutput(
            results=[f"out_{x}" for x in inputs.items],
        )

    spec = _register_cacheable_iterable(clean_registry, "cache-partial", run_tool)
    config = MockToolConfig(param1="v")

    # First call: cache "a" and "b"
    spec.function(MockIterableInput(items=["a", "b"]), config)
    assert call_count == 2

    # Second call: "a" cached, "c" new
    result = spec.function(MockIterableInput(items=["a", "c"]), config)
    assert call_count == 3  # only "c" dispatched
    assert result.results == ["out_a", "out_c"]


def test_cacheable_whole_output_hit_skips_dispatch(clean_registry, _setup_cache):
    """Cacheable non-iterable tool returns cached output on second call."""
    call_count = 0

    @clean_registry.register(
        key="cache-hit-whole",
        label="Whole Cache Hit",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Whole-output cache test",
        cacheable=True,
    )
    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += 1
        return MockToolOutput(result=f"processed_{inputs.input_data}")

    spec = clean_registry.get("cache-hit-whole")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="v")

    result1 = spec.function(inputs, config)
    assert call_count == 1
    assert result1.result == "processed_test"

    # Second call: cache hit
    result2 = spec.function(inputs, config)
    assert call_count == 1  # unchanged
    assert result2.result == "processed_test"


def test_cacheable_whole_output_different_inputs(clean_registry, _setup_cache):
    """Different inputs produce different cache entries for whole-output tools."""
    call_count = 0

    @clean_registry.register(
        key="cache-diff-inputs",
        label="Cache Diff Inputs",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Different inputs test",
        cacheable=True,
    )
    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += 1
        return MockToolOutput(result=f"processed_{inputs.input_data}")

    spec = clean_registry.get("cache-diff-inputs")
    config = MockToolConfig(param1="v")

    spec.function(MockToolInput(input_data="a"), config)
    assert call_count == 1

    spec.function(MockToolInput(input_data="b"), config)
    assert call_count == 2  # different input, cache miss

    # Original input still cached
    spec.function(MockToolInput(input_data="a"), config)
    assert call_count == 2  # cache hit


def test_no_cache_when_contextvar_none(clean_registry):
    """Non-cached tools skip all cache logic when no cache is set."""
    call_count = 0

    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += len(inputs.items)
        return MockIterableOutput(
            results=[f"out_{x}" for x in inputs.items],
        )

    spec = _register_cacheable_iterable(clean_registry, "no-ctx-cache", run_tool)
    config = MockToolConfig(param1="v")

    # No cache set (contextvar is None), so every call dispatches
    spec.function(MockIterableInput(items=["a"]), config)
    assert call_count == 1

    spec.function(MockIterableInput(items=["a"]), config)
    assert call_count == 2  # no caching, called again


def test_non_cacheable_tool_skips_cache_logic(clean_registry, _setup_cache):
    """Non-cacheable tool runs func every time even with active cache."""
    call_count = 0

    @clean_registry.register(
        key="non-cacheable",
        label="Non Cacheable",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Non-cacheable tool",
        cacheable=False,
    )
    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += 1
        return MockToolOutput(result=f"processed_{inputs.input_data}")

    spec = clean_registry.get("non-cacheable")
    inputs = MockToolInput(input_data="test")
    config = MockToolConfig(param1="v")

    spec.function(inputs, config)
    assert call_count == 1

    spec.function(inputs, config)
    assert call_count == 2  # no caching


def test_stochastic_unseeded_whole_output_skips_cache(clean_registry, _setup_cache):
    """Unseeded stochastic tools run every call even when cacheable=True."""
    call_count = 0

    @clean_registry.register(
        key="stochastic-whole-cache",
        label="Stochastic Whole Cache",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Stochastic whole-output cache test",
        cacheable=True,
        stochastic=True,
    )
    def run_tool(inputs, config=None, instance=None):
        nonlocal call_count
        call_count += 1
        return MockToolOutput(result=f"processed_{inputs.input_data}_{call_count}")

    spec = clean_registry.get("stochastic-whole-cache")
    assert spec.stochastic is True
    inputs = MockToolInput(input_data="test")

    unseeded_config = MockToolConfig(param1="v")
    result1 = spec.function(inputs, unseeded_config)
    result2 = spec.function(inputs, unseeded_config)
    assert call_count == 2
    assert result1.result == "processed_test_1"
    assert result2.result == "processed_test_2"

    seeded_config = MockToolConfig(param1="v", seed=123)
    result3 = spec.function(inputs, seeded_config)
    result4 = spec.function(inputs, seeded_config)
    assert call_count == 3
    assert result3.result == "processed_test_3"
    assert result4.result == "processed_test_3"


# ── Input/config coercion ───────────────────────────────────────────────────


class ParentInput(BaseToolInput):
    """Parent input with a shared field."""

    sequences: list[str] = Field(description="Input sequences")


class ChildInput(ParentInput):
    """Child input adding a field with a default."""

    uppercase: bool = Field(default=True, description="Whether to uppercase sequences")


class ParentConfig(BaseConfig):
    """Parent config with shared fields."""

    temperature: float = ConfigField(default=0.5, title="Temperature", description="Sampling temperature")


class ChildConfig(ParentConfig):
    """Child config adding a field and overriding a parent default."""

    temperature: float = ConfigField(default=0.1, title="Temperature", description="Sampling temperature")
    model_name: str = ConfigField(default="v2", title="Model Name", description="Model variant")


class CoercionOutput(MockToolOutputBase):
    """Output capturing the coerced values for assertions."""

    input_type: str = Field(description="Type name of the input received")
    config_type: str = Field(description="Type name of the config received")
    uppercase: bool = Field(description="Value of uppercase from input")
    model_name: str = Field(description="Value of model_name from config")
    temperature: float = Field(description="Value of temperature from config")


def _register_coercion_tool(registry, key):
    """Register a tool that records the types and values it receives."""

    @registry.register(
        key=key,
        label=key,
        category="test",
        input_class=ChildInput,
        config_class=ChildConfig,
        output_class=CoercionOutput,
        description="Coercion test tool",
    )
    def run(inputs: ChildInput, config: ChildConfig, instance=None) -> CoercionOutput:
        return CoercionOutput(
            input_type=type(inputs).__name__,
            config_type=type(config).__name__,
            uppercase=inputs.uppercase,
            model_name=config.model_name,
            temperature=config.temperature,
        )

    return registry.get(key)


def test_parent_config_coerced_with_child_defaults(clean_registry):
    """Parent config is coerced to child; child defaults take precedence."""
    spec = _register_coercion_tool(clean_registry, "coerce-config")
    inputs = ChildInput(sequences=["MKTL"])
    parent_config = ParentConfig(temperature=0.8)

    result = spec.function(inputs, parent_config)

    assert result.success
    assert result.config_type == "ChildConfig"
    assert result.temperature == 0.8  # explicitly set, preserved
    assert result.model_name == "v2"  # child default, not missing


def test_parent_config_unset_fields_use_child_defaults(clean_registry):
    """Unset parent fields get child defaults, not parent defaults."""
    spec = _register_coercion_tool(clean_registry, "coerce-config-defaults")
    inputs = ChildInput(sequences=["MKTL"])
    # temperature not explicitly set — parent default is 0.5, child default is 0.1
    parent_config = ParentConfig()

    result = spec.function(inputs, parent_config)

    assert result.success
    assert result.temperature == 0.1  # child default wins over parent default


def test_parent_input_coerced_with_child_defaults(clean_registry):
    """Parent input is coerced to child; child defaults fill missing fields."""
    spec = _register_coercion_tool(clean_registry, "coerce-input")
    parent_input = ParentInput(sequences=["MKTL"])
    config = ChildConfig()

    result = spec.function(parent_input, config)

    assert result.success
    assert result.input_type == "ChildInput"
    assert result.uppercase is True  # child default


def test_unrelated_config_raises_type_error(clean_registry):
    """Passing a config that is not the expected class or a parent raises TypeError."""
    spec = _register_coercion_tool(clean_registry, "coerce-unrelated")
    inputs = ChildInput(sequences=["MKTL"])
    unrelated_config = MockToolConfig(param1="oops")

    with pytest.raises(TypeError, match="must be ChildConfig"):
        spec.function(inputs, unrelated_config)


def test_unrelated_input_raises_type_error(clean_registry):
    """Passing an input that is not the expected class or a parent raises TypeError."""
    spec = _register_coercion_tool(clean_registry, "coerce-unrelated-input")
    unrelated_input = MockToolInput(input_data="oops")
    config = ChildConfig()

    with pytest.raises(TypeError, match="must be ChildInput"):
        spec.function(unrelated_input, config)


def test_exact_child_classes_not_coerced(clean_registry):
    """Passing the exact child classes skips coercion entirely."""
    spec = _register_coercion_tool(clean_registry, "coerce-noop")
    inputs = ChildInput(sequences=["MKTL"], uppercase=False)
    config = ChildConfig(temperature=0.3, model_name="v1")

    result = spec.function(inputs, config)

    assert result.success
    assert result.input_type == "ChildInput"
    assert result.config_type == "ChildConfig"
    assert result.uppercase is False
    assert result.temperature == 0.3
    assert result.model_name == "v1"


# ── preprocess hook ──────────────────────────────────────────────────────────


class PreprocessConfig(BaseConfig):
    """Config that transforms inputs via preprocess."""

    prefix: str = ConfigField(default="PRE", title="Prefix", description="Prefix to add")

    def preprocess(self, inputs):
        return inputs.model_copy(update={"input_data": f"{self.prefix}_{inputs.input_data}"})


def test_preprocess_hook_called_by_wrapper(clean_registry):
    """The @tool wrapper must call config.preprocess(inputs) before execution."""

    @clean_registry.register(
        key="preprocess-test",
        label="Preprocess Test",
        category="test",
        input_class=MockToolInput,
        config_class=PreprocessConfig,
        output_class=MockToolOutput,
        description="Test preprocess hook",
    )
    def run_tool(inputs, config=None, instance=None):
        return MockToolOutput(result=inputs.input_data)

    inputs = MockToolInput(input_data="hello")
    config = PreprocessConfig(prefix="PRE")
    result = run_tool(inputs, config)
    assert result.result == "PRE_hello"


def test_wrapper_executes_with_the_config_preprocess_returns(clean_registry):
    """The wrapper runs the tool with preprocess's returned config, not the caller's."""

    class ResolvingConfig(BaseConfig):
        """Config whose preprocess resolves a setting without touching the caller's copy."""

        resolved: bool = ConfigField(default=False, title="Resolved", description="Resolved flag")

        def preprocess(self, inputs):
            """Return a copy with resolved=True."""
            return inputs, self.model_copy(update={"resolved": True})

    @clean_registry.register(
        key="preprocess-config-return-test",
        label="Preprocess Config Return Test",
        category="test",
        input_class=MockToolInput,
        config_class=ResolvingConfig,
        output_class=MockToolOutput,
        description="Test preprocess config return",
    )
    def run_tool(inputs, config=None, instance=None):
        return MockToolOutput(result=str(config.resolved))

    config = ResolvingConfig()
    result = run_tool(MockToolInput(input_data="x"), config)

    assert result.result == "True"  # execution saw the resolved copy
    assert config.resolved is False  # the caller's config was left alone


def test_preprocess_mutating_self_is_refused(clean_registry):
    """A preprocess that assigns to self raises, naming the field and the fix."""

    class MutatingConfig(BaseConfig):
        """Config whose preprocess illegally assigns to self."""

        resolved: bool = ConfigField(default=False, title="Resolved", description="Resolved flag")

        def preprocess(self, inputs):
            """Assign to self, which the runtime guard must refuse."""
            self.resolved = True
            return inputs, self

    @clean_registry.register(
        key="preprocess-mutation-guard-test",
        label="Preprocess Mutation Guard Test",
        category="test",
        input_class=MockToolInput,
        config_class=MutatingConfig,
        output_class=MockToolOutput,
        description="Test preprocess mutation guard",
    )
    def run_tool(inputs, config=None, instance=None):
        return MockToolOutput(result="unreachable")

    with pytest.raises(TypeError, match="preprocess must not mutate its config"):
        run_tool(MockToolInput(input_data="x"), MutatingConfig())


def test_local_tool_reusing_one_config_preprocesses_every_call(clean_registry):
    """A config reused across local calls prepares inputs every time, not just the first.

    The completed marker rides on the config the wrapper executes with, so recording it on the
    caller's object would make later calls believe the work was done and run on raw inputs. That
    would skip whatever preprocess resolves, an MSA search or a model-based selection, with no
    error. Nothing here is remote, which is why the local path needs its own guard.
    """
    calls: list[str] = []

    class CountingConfig(BaseConfig):
        """Config whose preprocess records each invocation and rewrites the input."""

        def preprocess(self, inputs):
            """Prepare the inputs, recording that this ran."""
            calls.append(inputs.input_data)
            return inputs.model_copy(update={"input_data": f"prepared:{inputs.input_data}"})

    @clean_registry.register(
        key="preprocess-config-reuse-test",
        label="Preprocess Config Reuse Test",
        category="test",
        input_class=MockToolInput,
        config_class=CountingConfig,
        output_class=MockToolOutput,
        description="Test that a reused config still preprocesses",
    )
    def run_tool(inputs, config=None, instance=None):
        return MockToolOutput(result=inputs.input_data)

    config = CountingConfig()
    results = [run_tool(MockToolInput(input_data=item), config).result for item in ("a", "b", "c")]

    assert results == ["prepared:a", "prepared:b", "prepared:c"]
    assert calls == ["a", "b", "c"], "preprocess must run once per call, not once per config"
    assert config._preprocess_completed is False, "the caller's config must not be marked spent"


@pytest.mark.parametrize("returns_pair", [False, True], ids=["bare_inputs", "inputs_and_config"])
def test_run_preprocess_normalizes_both_return_shapes(returns_pair):
    """Both return shapes yield the pair: bare inputs keep the caller's settings, a pair the returned ones.

    Neither shape hands back the caller's own object, since the returned config records that
    preprocess has run and marking the caller's would make a later call reusing it skip preprocess.
    """

    class ShapeConfig(BaseConfig):
        """Config whose preprocess returns one shape or the other."""

        resolved: bool = ConfigField(default=False, title="Resolved", description="Resolved flag")

        def preprocess(self, inputs):
            """Return inputs alone, or inputs paired with a resolved copy."""
            prepared = inputs.model_copy(update={"input_data": "prepared"})
            if returns_pair:
                return prepared, self.model_copy(update={"resolved": True})
            return prepared

    config = ShapeConfig()
    inputs, used_config = run_preprocess(config, MockToolInput(input_data="x"))

    assert inputs.input_data == "prepared"
    assert used_config.resolved is returns_pair
    assert used_config is not config
    assert config._preprocess_completed is False


def test_run_preprocess_freezes_configs_held_in_collections():
    """A config nested inside a list field is frozen alongside one held directly."""

    class Leaf(BaseConfig):
        """Config held inside a collection."""

        x: int = ConfigField(default=0, title="X", description="X")

    class HoldsList(BaseConfig):
        """Config holding configs in a list field."""

        subs: list[Leaf] = ConfigField(default_factory=list, title="Subs", description="Subs")

        def preprocess(self, inputs):
            """Assign to a config inside a container field, which the guard must refuse."""
            self.subs[0].x = 99
            return inputs

    config = HoldsList(subs=[Leaf()])
    with pytest.raises(TypeError, match="preprocess must not mutate its config"):
        run_preprocess(config, MockToolInput(input_data="x"))
    assert config.subs[0].x == 0


def test_run_preprocess_terminates_on_a_cyclic_model_graph():
    """A self-referencing plain model reachable from the config does not loop the freeze walk."""

    class Node(BaseModel):
        """Plain model that can reference another instance."""

        peer: "Node | None" = None

    Node.model_rebuild()

    class HoldsCycle(BaseConfig):
        """Config holding a cyclic plain-model graph."""

        node: Node = ConfigField(default_factory=Node, title="Node", description="Node")

    first, second = Node(), Node()
    first.peer = second
    second.peer = first

    inputs, used_config = run_preprocess(HoldsCycle(node=first), MockToolInput(input_data="x"))

    assert inputs.input_data == "x"
    assert isinstance(used_config, HoldsCycle)


@pytest.mark.parametrize(
    "returned,match",
    [
        (lambda inputs, cfg: (inputs, cfg, cfg), "3-tuple"),
        (lambda inputs, cfg: (inputs, "not-a-config"), "must be a BaseConfig"),
    ],
    ids=["three_tuple", "second_element_not_a_config"],
)
def test_run_preprocess_rejects_malformed_returns(returned, match):
    """A preprocess return that is neither inputs nor (inputs, config) fails with a clear error."""

    class BadShapeConfig(BaseConfig):
        """Config whose preprocess returns an unsupported shape."""

        def preprocess(self, inputs):
            """Return a shape the contract does not allow."""
            return returned(inputs, self)

    with pytest.raises(TypeError, match=match):
        run_preprocess(BadShapeConfig(), MockToolInput(input_data="x"))


# ── get_links / get_doi ──────────────────────────────────────────────────────


def test_get_links():
    """get_links parses links.yaml, handles partial data, and rejects unknown tools."""
    # Full metadata (images now live in proto-assets, not links.yaml)
    links = ToolRegistry.get_links("alphafold3-prediction")
    assert links is not None
    assert "github" in links and "organizations" in links

    # Partial metadata (no github key)
    links = ToolRegistry.get_links("blast-search")
    assert links is not None and "github" not in links

    # No links.yaml
    assert ToolRegistry.get_links("sequence-fetch") is None

    # Unknown tool
    with pytest.raises(ValueError, match="nonexistent-tool"):
        ToolRegistry.get_links("nonexistent-tool")


def test_get_doi():
    """get_doi extracts DOI from both brace and quoted BibTeX formats."""
    # Curly-brace format: doi={...}
    assert ToolRegistry.get_doi("alphafold3-prediction") == "10.1038/s41586-024-07487-w"

    # Quoted format: doi="..."
    assert ToolRegistry.get_doi("evo2-sample") is not None

    # No DOI field / no citation file
    assert ToolRegistry.get_doi("minced-crispr") is None
    assert ToolRegistry.get_doi("random-protein-sample") is None

    # Unknown tool
    with pytest.raises(ValueError, match="nonexistent-tool"):
        ToolRegistry.get_doi("nonexistent-tool")


# ── get_docs_url / get_example_notebook_path ─────────────────────────────────


def test_get_docs_url():
    """get_docs_url computes URL from tool directory path (one page per dir)."""
    # Single-word tool dir: proto_tools/tools/causal_models/evo2/ → /tools/causal-models/evo2
    assert ToolRegistry.get_docs_url("evo2-sample") == "https://proto.evodesign.org/docs/tools/causal-models/evo2"

    # Multi-key tool dir: blast-search and blast-create-db share the blast/ dir
    assert (
        ToolRegistry.get_docs_url("blast-search") == "https://proto.evodesign.org/docs/tools/sequence-alignment/blast"
    )

    # Tool dir with no links.yaml still resolves — the URL is computed from path
    assert (
        ToolRegistry.get_docs_url("sequence-fetch")
        == "https://proto.evodesign.org/docs/tools/database-retrieval/sequence-fetch"
    )

    # Unknown tool
    with pytest.raises(ValueError, match="nonexistent-tool"):
        ToolRegistry.get_docs_url("nonexistent-tool")


def test_get_example_notebook_path():
    """get_example_notebook_path returns the path to examples/example.ipynb if present."""
    # Tool with example notebook
    path = ToolRegistry.get_example_notebook_path("evo2-sample")
    assert path is not None
    assert path.name == "example.ipynb"
    assert path.parent.name == "examples"
    assert path.exists()

    # Unknown tool
    with pytest.raises(ValueError, match="nonexistent-tool"):
        ToolRegistry.get_example_notebook_path("nonexistent-tool")


def test_get_example_notebook_path_returns_none_when_absent(clean_registry):
    """Registered tool with no examples/example.ipynb on disk returns None.

    Every shipped tool has an example notebook, so register a tool from this
    test file, whose directory has no examples/example.ipynb.
    """

    @clean_registry.register(
        key="no-notebook-tool",
        label="No Notebook Tool",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool with no example notebook on disk",
    )
    def no_notebook_tool(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
        return MockToolOutput(result="ok")

    assert clean_registry.get_example_notebook_path("no-notebook-tool") is None


def test_metadata_lookups_ignore_key_prefix_lookalikes(clean_registry):
    """A key that starts like a packaged toolkit's name does not inherit that toolkit's files or docs page."""

    @clean_registry.register(
        key="evo2-lookalike",
        label="Evo2 Lookalike",
        category="causal_models",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool whose key prefix matches the evo2 toolkit directory",
    )
    def evo2_lookalike(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
        return MockToolOutput(result="ok")

    assert clean_registry.get_citation("evo2-lookalike") is None
    assert clean_registry.get_links("evo2-lookalike") is None
    assert clean_registry.get_license("evo2-lookalike") is None
    assert clean_registry.get_example_notebook_path("evo2-lookalike") is None
    assert clean_registry.get_docs_url("evo2-lookalike") is None


def test_metadata_lookups_read_an_out_of_tree_toolkit_dir(clean_registry, tmp_path):
    """A tool defined outside proto_tools reads metadata from its own directory and has no docs page.

    The key (``ext-meta-run``) does not start with the toolkit dir name (``ext_meta_tk``), so the lookup must
    follow the defining file rather than the key.
    """
    toolkit_dir = tmp_path / "extpkg" / "tools" / "testing" / "ext_meta_tk"
    (toolkit_dir / "examples").mkdir(parents=True)
    (toolkit_dir / "cite.bib").write_text("@article{ext, title={Ext}, doi={10.1234/ext.5678}}\n")
    (toolkit_dir / "license.yaml").write_text("weights:\n  access: hf-gated\n")
    (toolkit_dir / "links.yaml").write_text("github: https://github.com/example/ext\n")
    (toolkit_dir / "examples" / "example.ipynb").write_text("{}")

    # Loading the run function from a file in the toolkit dir makes that file the tool's source_file.
    module_path = toolkit_dir / "ext_meta_tk.py"
    module_path.write_text("def run_ext_meta(inputs, config):\n    return None\n")
    spec = importlib.util.spec_from_file_location("ext_meta_tk", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clean_registry.register(
        key="ext-meta-run",
        label="External Metadata Tool",
        category="testing",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="Tool defined in an out-of-tree toolkit directory",
    )(module.run_ext_meta)

    assert clean_registry.get_doi("ext-meta-run") == "10.1234/ext.5678"
    assert clean_registry.get_weights_access("ext-meta-run") == "hf-gated"
    assert clean_registry.get_links("ext-meta-run") == {"github": "https://github.com/example/ext"}
    assert clean_registry.get_example_notebook_path("ext-meta-run") == toolkit_dir / "examples" / "example.ipynb"
    assert clean_registry.get_docs_url("ext-meta-run") is None


# ── post_process_iterable hook ──────────────────────────────────────────────


class MockIterableItem(BaseModel):
    name: str = Field(description="Cache key payload")
    stamp: int | None = Field(default=None, description="Batch size seen by the post-process hook")


class MockBatchAwareOutput(MockToolOutputBase):
    results: list[MockIterableItem] = Field(description="Stamped items")


class MockBatchAwareInput(BaseToolInput):
    items: list[MockIterableItem] = Field(description="Items to process")


def _register_batch_aware_tool(registry, key, run_fn, hook):
    registry.register(
        key=key,
        label=key,
        category="test",
        input_class=MockBatchAwareInput,
        config_class=MockToolConfig,
        output_class=MockBatchAwareOutput,
        description=key,
        iterable_input_fields=["items"],
        iterable_output_field="results",
        max_chunk_size=None,
        cacheable=True,
        post_process_iterable=hook,
    )(run_fn)
    return registry.get(key)


def _stamp_with_batch_size(items: list) -> None:
    n = len(items)
    for item in items:
        item.stamp = n


def test_post_process_iterable_runs_on_full_stitched_batch(clean_registry, _setup_cache):
    # Hook must see the full batch on every dispatch path: cache-stitch (inner
    # func sees only uncached items) AND full-cache-hit (inner func skipped).
    # Otherwise cached items keep stale stamps from a prior call's batch size.
    dispatched_sizes = []

    def run_tool(inputs, config=None, instance=None):
        dispatched_sizes.append(len(inputs.items))
        return MockBatchAwareOutput(results=[MockIterableItem(name=item.name) for item in inputs.items])

    def call(spec, names):
        return spec.function(MockBatchAwareInput(items=[MockIterableItem(name=n) for n in names]), config)

    spec = _register_batch_aware_tool(clean_registry, "post-process", run_tool, _stamp_with_batch_size)
    config = MockToolConfig(param1="v")

    assert all(r.stamp == 5 for r in call(spec, "abcde").results)
    stitched = call(spec, "abcdefgh")
    assert len(stitched.results) == 8 and all(r.stamp == 8 for r in stitched.results)
    assert all(r.stamp == 5 for r in call(spec, "abcde").results)  # full cache hit

    assert dispatched_sizes == [5, 3]


# ── @tool boundary: non-finite-float warning ──


class _NanFloatOutput(MockToolOutputBase):
    """Mock output exposing scalar / list / nested-dict float fields for NaN tests."""

    score: float | None = Field(default=None)
    scores: list[float | None] = Field(default_factory=list)
    nested: dict[str, list[float | None]] = Field(default_factory=dict)


def _register_nan_tool(clean_registry, key, output):
    @clean_registry.register(
        key=key,
        label="nan-test",
        category="testing",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=_NanFloatOutput,
        description="returns a fixed output for non-finite warning tests",
    )
    def _run(inputs, config=None, instance=None):
        return output

    return _run


def test_non_finite_floats_trigger_warning_and_propagate(clean_registry, caplog):
    """NaN/Inf in tool output are LEFT INTACT but produce a WARNING naming the paths."""
    output = _NanFloatOutput(score=float("nan"), scores=[1.0, float("inf"), -2.0])
    run = _register_nan_tool(clean_registry, "nan-scalar", output)

    with caplog.at_level(logging.WARNING, logger="proto_tools.tools.tool_registry"):
        result = run(MockToolInput(input_data="x"), MockToolConfig(param1="v"))

    assert math.isnan(result.score)
    assert math.isinf(result.scores[1])
    assert result.scores[0] == 1.0
    assert result.scores[2] == -2.0
    assert any("nan-scalar" in r.message and "score" in r.message for r in caplog.records)


def test_finite_output_passes_through_silently(clean_registry, caplog):
    """All-finite outputs trigger no warning and no value changes."""
    output = _NanFloatOutput(score=2.5, scores=[1.0, 3.0])
    run = _register_nan_tool(clean_registry, "nan-clean", output)

    with caplog.at_level(logging.WARNING, logger="proto_tools.tools.tool_registry"):
        result = run(MockToolInput(input_data="x"), MockToolConfig(param1="v"))

    assert result.score == 2.5
    assert result.scores == [1.0, 3.0]
    assert not any("non-finite" in r.message for r in caplog.records)


def test_non_finite_in_nested_container_surfaced(clean_registry, caplog):
    """Recursion through nested dict[str, list[float]] finds deep non-finite values."""
    output = _NanFloatOutput(nested={"a": [1.0, float("-inf")], "b": [float("nan")]})
    run = _register_nan_tool(clean_registry, "nan-nested", output)

    with caplog.at_level(logging.WARNING, logger="proto_tools.tools.tool_registry"):
        result = run(MockToolInput(input_data="x"), MockToolConfig(param1="v"))

    assert math.isinf(result.nested["a"][1])
    assert math.isnan(result.nested["b"][0])
    msgs = " ".join(r.message for r in caplog.records)
    assert "nested.a[1]" in msgs and "nested.b[0]" in msgs


# ── Iterable timeout scaling ─────────────────────────────────────────────────


def test_iterable_dispatch_scales_config_timeout_by_item_count(clean_registry):
    """A multi-item iterable dispatch scales config.timeout by item count."""
    seen_timeouts: list[int | None] = []

    def run_fn(inputs, config, instance=None):
        seen_timeouts.append(config.timeout)
        return AnotherMockToolOutput(processed_data=list(inputs.sequences), count=len(inputs.sequences))

    decorated = clean_registry.register(
        key="mock-iterable-timeout",
        label="Mock",
        category="testing",
        input_class=AnotherMockToolInput,
        config_class=AnotherMockToolConfig,
        output_class=AnotherMockToolOutput,
        description="mock",
        iterable_input_fields=["sequences"],
        iterable_output_field="processed_data",
        max_chunk_size=None,
    )(run_fn)

    config = AnotherMockToolConfig(timeout=100)
    decorated(AnotherMockToolInput(sequences=["a", "b", "c", "d", "e"]), config)
    assert seen_timeouts == [500], "5 items x 100s base should give a 500s effective timeout"


def test_single_item_iterable_dispatch_does_not_scale_timeout(clean_registry):
    """A single-item iterable dispatch leaves config.timeout untouched."""
    seen_timeouts: list[int | None] = []

    def run_fn(inputs, config, instance=None):
        seen_timeouts.append(config.timeout)
        return AnotherMockToolOutput(processed_data=list(inputs.sequences), count=len(inputs.sequences))

    decorated = clean_registry.register(
        key="mock-iterable-timeout-singleton",
        label="Mock",
        category="testing",
        input_class=AnotherMockToolInput,
        config_class=AnotherMockToolConfig,
        output_class=AnotherMockToolOutput,
        description="mock",
        iterable_input_fields=["sequences"],
        iterable_output_field="processed_data",
        max_chunk_size=None,
    )(run_fn)

    config = AnotherMockToolConfig(timeout=100)
    decorated(AnotherMockToolInput(sequences=["a"]), config)
    assert seen_timeouts == [100]


def test_iterable_dispatch_no_scaling_when_timeout_none(clean_registry):
    """``timeout=None`` means wait forever — never scale a None into a number."""
    seen_timeouts: list[int | None] = []

    def run_fn(inputs, config, instance=None):
        seen_timeouts.append(config.timeout)
        return AnotherMockToolOutput(processed_data=list(inputs.sequences), count=len(inputs.sequences))

    decorated = clean_registry.register(
        key="mock-iterable-timeout-none",
        label="Mock",
        category="testing",
        input_class=AnotherMockToolInput,
        config_class=AnotherMockToolConfig,
        output_class=AnotherMockToolOutput,
        description="mock",
        iterable_input_fields=["sequences"],
        iterable_output_field="processed_data",
        max_chunk_size=None,
    )(run_fn)

    config = AnotherMockToolConfig(timeout=None)
    decorated(AnotherMockToolInput(sequences=["a", "b", "c"]), config)
    assert seen_timeouts == [None]


def test_iterable_dispatch_respects_effective_timeout_override(clean_registry):
    """When ``effective_timeout()`` returns None (e.g. colabfold's metagenomic gate), do not scale."""
    seen_effective: list[int | None] = []

    class UnboundedConfig(AnotherMockToolConfig):
        unbounded: bool = ConfigField(
            default=False, title="Unbounded", description="If True, effective_timeout returns None"
        )

        def effective_timeout(self) -> int | None:
            if self.unbounded and "timeout" not in self.model_fields_set:
                return None
            return self.timeout

    def run_fn(inputs, config, instance=None):
        seen_effective.append(config.effective_timeout())
        return AnotherMockToolOutput(processed_data=list(inputs.sequences), count=len(inputs.sequences))

    decorated = clean_registry.register(
        key="mock-iterable-effective-timeout",
        label="Mock",
        category="testing",
        input_class=AnotherMockToolInput,
        config_class=UnboundedConfig,
        output_class=AnotherMockToolOutput,
        description="mock",
        iterable_input_fields=["sequences"],
        iterable_output_field="processed_data",
        max_chunk_size=None,
    )(run_fn)

    config = UnboundedConfig(unbounded=True)
    decorated(AnotherMockToolInput(sequences=["a", "b", "c"]), config)
    assert seen_effective == [None], (
        "effective_timeout() override returning None must be honored — scaling must not "
        "fire model_copy and contaminate model_fields_set"
    )


def test_non_iterable_tool_rejects_max_chunk_size(clean_registry):
    """max_chunk_size is meaningless without an iterable field, so it is refused there."""
    with pytest.raises(ValueError, match="only valid for iterable tools"):

        @clean_registry.register(
            key="scalar-with-chunk",
            label="Scalar",
            category="test",
            input_class=MockToolInput,
            config_class=MockToolConfig,
            output_class=MockToolOutput,
            description="not iterable but sets max_chunk_size",
            max_chunk_size=4,
        )
        def _f(inputs: MockToolInput, config: MockToolConfig) -> MockToolOutput:
            return MockToolOutput(tool_id="scalar-with-chunk", execution_time=0.0, success=True, result="x")


def test_exact_model_revalidation_excludes_computed_fields() -> None:
    """Computed outputs are omitted when an exact model is revalidated."""
    from proto_tools.tools import tool_registry

    class _Computed(BaseModel):
        model_config = ConfigDict(extra="forbid")

        value: int

        @computed_field
        @property
        def doubled(self) -> int:
            return self.value * 2

    instance = _Computed(value=2)
    assert instance.model_dump()["doubled"] == 4
    assert tool_registry._coerce_model(instance, _Computed, "some-tool", "input") is instance


def test_under_floor_pydantic_names_itself_instead_of_raising_typeerror() -> None:
    """A dependency mismatch must not read like a bug in the tool.

    Every tool call revalidates its input through
    ``model_dump(exclude_computed_fields=...)``, a keyword added in pydantic 2.12
    and declared as the floor in pyproject. Under an older resolve, the bare
    ``TypeError`` would otherwise surface from inside the wrapper on the first call
    and look like a broken tool.
    """
    from proto_tools.tools import tool_registry

    class _Old(BaseModel):
        value: int = 1

        def model_dump(self, **kwargs):  # type: ignore[override]
            if "exclude_computed_fields" in kwargs:
                raise TypeError("BaseModel.model_dump() got an unexpected keyword argument 'exclude_computed_fields'")
            return super().model_dump(**{k: v for k, v in kwargs.items() if k != "exclude_computed_fields"})

    with pytest.raises(RuntimeError) as excinfo:
        tool_registry._coerce_model(_Old(), _Old, "some-tool", "input")
    message = str(excinfo.value)
    assert "pydantic>=2.12" in message
    assert "some-tool" in message

    class _Other(BaseModel):
        value: int = 1

        def model_dump(self, **kwargs):  # type: ignore[override]
            raise TypeError("something else entirely")

    with pytest.raises(TypeError, match="something else entirely"):
        tool_registry._coerce_model(_Other(), _Other, "some-tool", "input")


# ── config.timeout for in-process network tools (#343) ───────────────────────
def _register_http_tool(registry, key, url, calls):
    """Register an in-process tool that GETs ``url`` through the shared HTTP session."""
    from proto_tools.utils import build_http_session

    def tool(inputs, config, instance=None):
        calls.append(time.monotonic())
        with build_http_session(http_retries=2, backoff_seconds=0.0, user_agent="test", mount_http=True) as session:
            session.get(url, timeout=15).raise_for_status()
        return MockToolOutput(result="unexpected")

    registry.register(
        key=key,
        label=key,
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description=key,
    )(tool)
    return registry.get(key)


@pytest.mark.parametrize("handler_name", ["TricklingHandler", "RetryAfterHandler"])
def test_in_process_http_tool_honors_config_timeout(clean_registry, fast_retry, handler_name):
    """A slow server fails the call with TimeoutError near config.timeout, not after the server gives up."""
    from tests import _http_servers

    calls: list[float] = []
    with _http_servers.serve(getattr(_http_servers, handler_name)) as server:
        spec = _register_http_tool(clean_registry, f"http-timeout-{handler_name.lower()}", server.url, calls)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            spec.function(MockToolInput(input_data="x"), MockToolConfig(param1="v", timeout=2))
        elapsed = time.monotonic() - started
    assert 1.9 <= elapsed < 3.0
    assert len(calls) == 1


def test_connection_error_retries_share_one_timeout_budget(clean_registry, monkeypatch):
    """Registry retries of a transient failure draw on the same config.timeout, not a fresh one each."""
    import proto_tools.tools.tool_registry as reg_module

    monkeypatch.setattr(reg_module, "RETRY_DELAY", 0.6)
    calls = 0

    def tool(inputs, config, instance=None):
        nonlocal calls
        calls += 1
        time.sleep(0.6)
        raise ConnectionError("connection reset")

    clean_registry.register(
        key="retry-budget",
        label="retry-budget",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="retry-budget",
    )(tool)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        clean_registry.get("retry-budget").function(
            MockToolInput(input_data="x"), MockToolConfig(param1="v", timeout=1)
        )
    assert 0.95 <= time.monotonic() - started < 2.5
    assert calls < 1 + MAX_RETRIES


def test_tool_instance_tool_retries_ignore_the_timeout(clean_registry, tmp_path, monkeypatch):
    """A tool with a standalone env keeps every retry and full backoff, as before, whatever its timeout."""
    import proto_tools.tools.tool_registry as reg_module

    monkeypatch.setattr(reg_module, "RETRY_DELAY", 0.3)
    calls = 0

    def tool(inputs, config, instance=None):
        nonlocal calls
        calls += 1
        raise ConnectionError("connection reset")

    clean_registry.register(
        key="standalone-retry",
        label="standalone-retry",
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description="standalone-retry",
    )(tool)
    spec = clean_registry.get("standalone-retry")
    (tmp_path / "standalone").mkdir()
    spec.source_file = tmp_path / "tool.py"

    started = time.monotonic()
    with pytest.raises(ConnectionError):
        spec.function(MockToolInput(input_data="x"), MockToolConfig(param1="v", timeout=1))
    assert calls == 1 + MAX_RETRIES
    assert time.monotonic() - started >= 0.3 * (1 + 2 + 4)


@pytest.mark.parametrize("standalone", [False, True])
def test_only_tools_without_a_tool_instance_run_under_the_deadline(clean_registry, tmp_path, standalone):
    """In-process tools get config.timeout as a deadline; tools with a standalone env keep ToolInstance's timeout."""
    from proto_tools.utils.deadlines import remaining

    seen: list[float | None] = []

    def tool(inputs, config, instance=None):
        seen.append(remaining())
        return MockToolOutput(result="ok")

    key = f"deadline-scope-{standalone}"
    clean_registry.register(
        key=key,
        label=key,
        category="test",
        input_class=MockToolInput,
        config_class=MockToolConfig,
        output_class=MockToolOutput,
        description=key,
    )(tool)
    spec = clean_registry.get(key)
    if standalone:
        (tmp_path / "standalone").mkdir()
        spec.source_file = tmp_path / "tool.py"
    assert spec.has_standalone_env is standalone

    spec.function(MockToolInput(input_data="x"), MockToolConfig(param1="v", timeout=60))
    if standalone:
        assert seen == [None]
    else:
        assert seen[0] is not None and 59 < seen[0] <= 60


# ── record_calls ─────────────────────────────────────────────────────────────


def _ok_tool(inputs, config, instance=None):
    return MockToolOutput(result="ok")


def test_record_calls_records_each_tool_with_the_version_its_output_carries(clean_registry, monkeypatch):
    """A call inside the block is recorded once, with the same version stamped on its output."""
    # Mock tools have no versions.yaml, so give each a distinct version the record must match
    monkeypatch.setattr("proto_tools.tools.tool_registry._tool_version", lambda key: f"1.0.0+{key}")
    with clean_registry.record_calls() as calls:
        first = _register_and_run(clean_registry, "recorded-a", _ok_tool)
        clean_registry.get("recorded-a").function(MockToolInput(input_data="again"), MockToolConfig(param1="v"))
        second = _register_and_run(clean_registry, "recorded-b", _ok_tool)
    assert calls == {"recorded-a": first.tool_version, "recorded-b": second.tool_version}
    assert first.tool_version != second.tool_version
    assert list(calls) == ["recorded-a", "recorded-b"], "first-call order"


def test_record_calls_ignores_calls_outside_the_block(clean_registry):
    """Calls before or after the block are not recorded (control for the test above)."""
    _register_and_run(clean_registry, "before-block", _ok_tool)
    with clean_registry.record_calls() as calls:
        pass
    clean_registry.get("before-block").function(MockToolInput(input_data="after"), MockToolConfig(param1="v"))
    assert calls == {}


def test_record_calls_nests(clean_registry):
    """An inner block sees only its own calls; the outer block sees every call made while it is open."""
    with clean_registry.record_calls() as outer:
        _register_and_run(clean_registry, "outer-only", _ok_tool)
        with clean_registry.record_calls() as inner:
            _register_and_run(clean_registry, "both", _ok_tool)
    assert set(inner) == {"both"}
    assert set(outer) == {"outer-only", "both"}


def test_record_calls_records_a_call_that_raises(clean_registry):
    """A failed call still ran the tool, so it is recorded."""

    def failing(inputs, config, instance=None):
        raise ValueError("bad input")

    with clean_registry.record_calls() as calls, pytest.raises(ValueError, match="bad input"):
        _register_and_run(clean_registry, "raises", failing)
    assert set(calls) == {"raises"}


def test_record_calls_records_a_call_a_dispatch_backend_serves(clean_registry):
    """A call routed to a dispatch backend (e.g. Modal) never runs locally but is recorded."""
    clean_registry.configure_dispatch_backend(lambda key, inputs, config: MockToolOutput(result="remote"))
    try:
        with clean_registry.record_calls() as calls:
            result = _register_and_run(clean_registry, "remote-tool", _ok_tool)
    finally:
        clean_registry.clear_dispatch_backend()
    assert result.result == "remote"
    assert set(calls) == {"remote-tool"}


def test_record_calls_sees_threads_run_in_a_copy_of_its_context_only(clean_registry):
    """ToolPool runs its workers in a copy of the caller's context, so their calls count; a plain thread's don't."""
    import contextvars
    import threading

    _register_and_run(clean_registry, "threaded", _ok_tool)
    call = (clean_registry.get("threaded").function, MockToolInput(input_data="t"), MockToolConfig(param1="v"))

    def run_in_thread(copy_context: bool) -> dict[str, str | None]:
        with clean_registry.record_calls() as calls:
            # The copy is taken inside the block, as ToolPool takes it inside the program's run
            target, args = (contextvars.copy_context().run, call) if copy_context else (call[0], call[1:])
            thread = threading.Thread(target=target, args=args)
            thread.start()
            thread.join()
        return calls

    assert set(run_in_thread(copy_context=True)) == {"threaded"}
    assert run_in_thread(copy_context=False) == {}
