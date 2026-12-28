"""tests/tool_infra_tests/test_backend_config.py.

Tests for the backend-aware config layer: resolving a call's backend and device
(``BaseConfig.resolve_execution``), the ``backend_incompatible_values`` field marker,
``GPUToolConfig``'s device default and init-time refusal, the typed refusals and
``find_backend_error``, the schema's backend choices, and the registry stamping the resolved
backend on the config and recording it on every output.

A throwaway ``mockbe`` backend runs on ``cuda`` (and ``cpu`` where a test says so) with a hardware
check the test controls.
"""

from __future__ import annotations

import logging
import pickle
from unittest.mock import patch

import pytest
from pydantic import Field

import proto_tools.backends as backends
from proto_tools.backends import (
    BACKEND_ENV_VAR,
    REFERENCE,
    BackendHardwareError,
    BackendSpec,
    BackendUnavailableError,
    IncompatibleCombination,
    IncompatibleConfigSettingError,
    IncompatibleDeviceError,
    NoCompatibleBackendError,
    find_backend_error,
)
from proto_tools.tools.tool_registry import _CAPTURE_ERRORS_ENV_VAR, ToolRegistry
from proto_tools.utils import BaseConfig, BaseToolInput, ConfigField, GPUToolConfig
from proto_tools.utils.tool_cache import ToolCache, _program_tool_cache
from tests._gpu_mocks import fake_gpus, install_fake_gpus
from tests.tool_infra_tests.test_export_functionality import MockToolOutputBase


class _Config(GPUToolConfig):
    """A GPU config implementing the mock backend.

    Attributes:
        templates (bool): Implemented on reference only.
        mode (str): ``mockbe`` implements only ``"fast"``.
    """

    available_backends = (REFERENCE, "mockbe")

    templates: bool = ConfigField(
        default=False, title="Templates", description="Use templates.", backend_incompatible_values={"mockbe": (True,)}
    )
    mode: str = ConfigField(
        default="fast",
        title="Mode",
        description="Search mode.",
        backend_incompatible_values={"mockbe": ("thorough",)},
    )


class _ReferenceOnly(GPUToolConfig):
    """A GPU config on the reference backend alone."""


@pytest.fixture
def mock_backend(monkeypatch):
    """Register ``mockbe`` on cuda, with a hardware check reading ``state['reason']``."""
    state: dict[str, str | None] = {"reason": None}

    def register(**overrides) -> None:
        spec = BackendSpec(
            name="mockbe",
            label="Mock",
            description="Test backend.",
            supported_devices=frozenset({"cuda"}),
            hardware_reason=lambda _device: state["reason"],
        )
        monkeypatch.setitem(backends._BACKENDS, "mockbe", BackendSpec(**{**vars(spec), **overrides}))

    register()
    state["register"] = register  # type: ignore[assignment]
    monkeypatch.delenv(BACKEND_ENV_VAR, raising=False)
    return state


def _prefer_mockbe_here(state) -> None:
    state["register"](preferred_on=frozenset({backends.platform_key()}))


# ── Resolution ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("config", "env", "preferred", "hardware_reason", "device", "expected"),
    [
        ({"backend": "mockbe"}, None, False, None, "cuda", "mockbe"),  # explicit wins
        ({}, None, False, None, "cuda", REFERENCE),  # nothing asks for mockbe
        ({}, "mockbe", False, None, "cuda:1", "mockbe"),  # PROTO_BACKEND
        ({}, None, True, None, "cuda", "mockbe"),  # preferred on this platform
        ({}, "mockbe", True, "old driver", "cuda", REFERENCE),  # hardware refuses: fall back
        ({}, "mockbe", True, None, "cpu", REFERENCE),  # mockbe has no cpu: fall back
        ({"templates": True}, "mockbe", False, None, "cuda", REFERENCE),  # unimplemented setting: fall back
        ({}, None, True, None, "modal", REFERENCE),  # a remote device runs reference
    ],
)
def test_resolve_execution(monkeypatch, mock_backend, config, env, preferred, hardware_reason, device, expected):
    if env:
        monkeypatch.setenv(BACKEND_ENV_VAR, env)
    if preferred:
        _prefer_mockbe_here(mock_backend)
    mock_backend["reason"] = hardware_reason
    assert _Config(**config).resolve_execution(device) == (expected, device)


def test_proto_backend_naming_a_backend_the_tool_lacks_is_passed_over(monkeypatch, mock_backend):
    monkeypatch.setenv(BACKEND_ENV_VAR, "mockbe")
    assert _ReferenceOnly().resolve_execution("cuda") == (REFERENCE, "cuda")


def test_unknown_proto_backend_is_refused(monkeypatch, mock_backend):
    monkeypatch.setenv(BACKEND_ENV_VAR, "nosuch")
    with pytest.raises(ValueError, match="Unknown backend 'nosuch'"):
        _Config().resolve_execution("cuda")


def test_explicit_backend_raises_its_own_refusal(mock_backend):
    mock_backend["reason"] = "driver too old"
    with pytest.raises(BackendHardwareError, match="driver too old") as caught:
        _Config(backend="mockbe").resolve_execution("cuda")
    assert caught.value.backend == "mockbe"
    assert caught.value.reason == "backend 'mockbe' cannot run on this machine: driver too old"


def test_no_candidate_lists_every_refusal(monkeypatch, mock_backend):
    class _NoReference(_Config):
        """Narrows reference to cpu, so a cuda call has nowhere to go once mockbe refuses."""

        def backend_supported_devices(self, backend: str) -> frozenset[str]:
            return frozenset({"cpu"}) if backend == REFERENCE else super().backend_supported_devices(backend)

    monkeypatch.setenv(BACKEND_ENV_VAR, "mockbe")
    mock_backend["reason"] = "driver too old"
    with pytest.raises(NoCompatibleBackendError) as caught:
        _NoReference(device="cpu").resolve_execution("cuda")
    error = caught.value
    assert list(error.errors) == ["mockbe", REFERENCE]
    assert isinstance(error.errors["mockbe"], BackendHardwareError)
    assert isinstance(error.errors[REFERENCE], IncompatibleDeviceError)
    assert "- backend 'mockbe' cannot run on this machine: driver too old" in str(error)
    assert "- backend 'reference' runs on cpu, not cuda" in str(error)


# ── Markers and overrides ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("settings", "field", "value"),
    [({"templates": True}, "templates", True), ({"mode": "thorough"}, "mode", "thorough")],
)
def test_markers_refuse_an_explicit_backend_at_init(mock_backend, settings, field, value):
    with pytest.raises(ValueError) as caught:
        _Config(backend="mockbe", **settings)
    error = find_backend_error(caught.value)
    assert isinstance(error, IncompatibleConfigSettingError)
    assert (error.backend, error.settings) == ("mockbe", {field: value})
    assert error.reason == f"{field}={value!r} is not implemented for backend 'mockbe'"


def test_markers_allow_values_not_listed(mock_backend):
    assert _Config(backend="mockbe", templates=False, mode="fast").backend == "mockbe"
    assert _Config(templates=True, mode="thorough").incompatible_backend_reason(REFERENCE, "cuda") is None


def test_marker_values_must_be_a_tuple():
    with pytest.raises(TypeError, match="must be a tuple"):
        ConfigField(default="auto", title="Msa", description="m", backend_incompatible_values={"mockbe": ("server")})


def test_marker_does_not_equate_bools_with_ints(mock_backend):
    class _Mixed(GPUToolConfig):
        """``mockbe`` refuses ``True`` but not the integer 1."""

        available_backends = (REFERENCE, "mockbe")

        limit: int | bool = ConfigField(
            default=False, title="Limit", description="l", backend_incompatible_values={"mockbe": (True,)}
        )

    assert _Mixed(limit=1).incompatible_backend_reason("mockbe", "cuda") is None
    assert (
        _Mixed(limit=True).incompatible_backend_reason("mockbe", "cuda")
        == "limit=True is not implemented for backend 'mockbe'"
    )


def test_marker_metadata_reaches_the_schema(mock_backend):
    properties = _Config.model_json_schema()["properties"]
    assert properties["templates"]["backend_incompatible_values"] == {"mockbe": [True]}
    assert properties["mode"]["backend_incompatible_values"] == {"mockbe": ["thorough"]}


def test_device_qualified_marker_refuses_only_that_kind(mock_backend):
    class _PerBuild(GPUToolConfig):
        """``mockbe`` lacks bf16 on its cpu build only."""

        available_backends = (REFERENCE, "mockbe")

        precision: str = ConfigField(
            default="fp32",
            title="Precision",
            description="Compute precision.",
            backend_incompatible_values={"mockbe:cpu": ("bf16",)},
        )

    mock_backend["register"](supported_devices=frozenset({"cpu", "cuda"}))
    assert _PerBuild(backend="mockbe", device="cuda", precision="bf16").resolve_execution("cuda") == ("mockbe", "cuda")
    with pytest.raises(ValueError) as caught:
        _PerBuild(backend="mockbe", device="cpu", precision="bf16")
    error = find_backend_error(caught.value)
    assert isinstance(error, IncompatibleConfigSettingError)
    assert error.settings == {"precision": "bf16"}
    assert error.reason == "precision='bf16' is not implemented for backend 'mockbe' on cpu"
    mock_backend["register"](
        supported_devices=frozenset({"cpu", "cuda"}), preferred_on=frozenset({backends.platform_key()})
    )
    assert _PerBuild(precision="bf16").resolve_execution("cuda") == ("mockbe", "cuda")
    assert _PerBuild(device="cpu", precision="bf16").resolve_execution("cpu") == (REFERENCE, "cpu")


class _Combos(GPUToolConfig):
    """``mockbe`` lacks fast bf16, and on cpu it lacks templates with a depth of 0."""

    available_backends = (REFERENCE, "mockbe")
    backend_incompatible_combinations = (
        IncompatibleCombination("mockbe", {"mode": ("fast",), "precision": ("bf16", "fp8")}),
        IncompatibleCombination("mockbe:cpu", {"templates": (True,), "depth": (0,)}),
    )

    mode: str = ConfigField(default="fast", title="Mode", description="m")
    precision: str = ConfigField(default="fp32", title="Precision", description="p")
    templates: bool = ConfigField(default=False, title="Templates", description="t")
    depth: int = ConfigField(default=0, title="Depth", description="d")


def test_combination_refuses_only_the_full_combination(mock_backend):
    mock_backend["register"](supported_devices=frozenset({"cpu", "cuda"}))
    with pytest.raises(ValueError) as caught:
        _Combos(backend="mockbe", precision="fp8")
    error = find_backend_error(caught.value)
    assert isinstance(error, IncompatibleConfigSettingError)
    assert error.settings == {"mode": "fast", "precision": "fp8"}
    assert error.reason == "mode='fast' with precision='fp8' is not implemented for backend 'mockbe'"
    assert _Combos(backend="mockbe", mode="slow", precision="bf16").backend == "mockbe"
    assert _Combos(backend="mockbe").backend == "mockbe"


def test_build_specific_combination(mock_backend):
    mock_backend["register"](supported_devices=frozenset({"cpu", "cuda"}))
    assert _Combos(backend="mockbe", templates=True, device="cuda").backend == "mockbe"
    with pytest.raises(ValueError, match="templates=True with depth=0 is not implemented for backend 'mockbe' on cpu"):
        _Combos(backend="mockbe", templates=True, device="cpu")
    mock_backend["register"](
        supported_devices=frozenset({"cpu", "cuda"}), preferred_on=frozenset({backends.platform_key()})
    )
    assert _Combos(templates=True, device="cpu").resolve_execution("cpu") == (REFERENCE, "cpu")
    assert _Combos(templates=True).resolve_execution("cuda") == ("mockbe", "cuda")


def test_combination_reaches_the_schema():
    assert _Combos.model_json_schema()["backend_incompatible_combinations"] == [
        {"backend": "mockbe", "values": {"mode": ["fast"], "precision": ["bf16", "fp8"]}},
        {"backend": "mockbe:cpu", "values": {"templates": [True], "depth": [0]}},
    ]
    assert "backend_incompatible_combinations" not in _Config.model_json_schema()


@pytest.mark.parametrize(
    ("values", "match"),
    [({"mode": ("fast",)}, "two or more fields"), ({"mode": ("fast"), "precision": ("bf16",)}, "must be a tuple")],
)
def test_combination_rejects_malformed_values(values, match):
    with pytest.raises(TypeError, match=match):
        IncompatibleCombination("mockbe", values)


def test_combination_naming_an_unknown_field_is_rejected():
    with pytest.raises(TypeError, match=r"names no field \['modee'\]"):

        class _Typo(GPUToolConfig):
            """A combination with a misspelled field."""

            backend_incompatible_combinations = (IncompatibleCombination("mockbe", {"modee": ("x",), "seed": (1,)}),)


def test_override_composes_with_markers(mock_backend):
    class _Picky(_Config):
        """Refuses mockbe for a pair of fields no single marker covers."""

        def incompatible_backend_reason(self, backend: str, device: str) -> str | None:
            if backend == "mockbe" and self.seed is not None and self.mode == "fast":
                return f"seeded fast mode is not implemented for backend {backend!r}"
            return super().incompatible_backend_reason(backend, device)

    with pytest.raises(ValueError, match="seeded fast mode") as caught:
        _Picky(backend="mockbe", seed=1)
    assert find_backend_error(caught.value).settings == {}
    with pytest.raises(ValueError, match="templates=True is not implemented"):
        _Picky(backend="mockbe", templates=True)
    with pytest.raises(ValueError, match="seeded fast mode") as caught:
        _Picky(backend="mockbe", seed=1, templates=True)
    error = find_backend_error(caught.value)
    assert error.settings == {}, "the override's reason must not borrow a marker's settings"


def test_backend_the_tool_does_not_implement_is_refused(mock_backend):
    with pytest.raises(ValueError, match="backend 'mockbe' is not implemented by this tool") as caught:
        _ReferenceOnly(backend="mockbe")
    assert type(find_backend_error(caught.value)) is BackendUnavailableError


# ── GPUToolConfig ────────────────────────────────────────────────────────────────


def test_gpu_config_defaults_to_gpu():
    assert _ReferenceOnly().device == "gpu"
    assert BaseConfig().device == "cpu"


def test_gpu_config_refuses_a_device_kind_at_init(mock_backend):
    with pytest.raises(ValueError, match="runs on cuda, not cpu") as caught:
        _Config(backend="mockbe", device="cpu")
    error = find_backend_error(caught.value)
    assert isinstance(error, IncompatibleDeviceError) and error.device == "cpu"


def test_gpu_config_refusal_names_the_tool(monkeypatch, mock_backend):
    class _Named(_Config):
        """A config registered as ``named-tool``."""

    monkeypatch.setattr(_Named, "tool_key", "named-tool")
    with pytest.raises(ValueError, match="named-tool: backend 'mockbe' runs on cuda, not cpu"):
        _Named(backend="mockbe", device="cpu")


def test_gpu_config_refuses_a_kind_no_backend_runs_on(mock_backend):
    class _CudaOnly(_Config):
        """Reference narrowed to cuda, like mockbe."""

        def backend_supported_devices(self, backend: str) -> frozenset[str]:
            return frozenset({"cuda"})

    with pytest.raises(ValueError) as caught:
        _CudaOnly(device="cpu")
    assert set(find_backend_error(caught.value).errors) == {REFERENCE, "mockbe"}
    assert _Config(device="cpu").device == "cpu"  # reference runs on cpu
    assert _Config(device="modal").device == "modal"


def test_uses_gpu_requires_gpu_config(clean_registry):
    with pytest.raises(ValueError, match="uses_gpu=True requires a config that inherits GPUToolConfig"):
        _register(clean_registry, "plain-gpu-tool", BaseConfig, uses_gpu=True)


def test_gpu_tool_config_requires_uses_gpu(clean_registry):
    with pytest.raises(ValueError, match="GPUToolConfig requires uses_gpu=True"):
        _register(clean_registry, "cpu-tool-on-gpu-config", _ReferenceOnly)


# ── Errors ───────────────────────────────────────────────────────────────────


def test_refusals_are_value_errors_and_pickle():
    error = IncompatibleConfigSettingError("t", "mockbe", "x=1 is not implemented for backend 'mockbe'", {"x": 1})
    assert isinstance(error, ValueError)
    assert str(error) == "t: x=1 is not implemented for backend 'mockbe'"
    restored = pickle.loads(pickle.dumps(error))  # noqa: S301 -- round-trips our own object
    assert (type(restored), str(restored), restored.settings) == (IncompatibleConfigSettingError, str(error), {"x": 1})


def test_find_backend_error_follows_the_cause_chain():
    refusal = BackendHardwareError("t", "mockbe", "no GPU")
    try:
        try:
            raise refusal
        except BackendHardwareError as inner:
            raise RuntimeError("dispatch failed") from inner
    except RuntimeError as outer:
        assert find_backend_error(outer) is refusal
    assert find_backend_error(RuntimeError("unrelated")) is None


# ── Schema ───────────────────────────────────────────────────────────────────


def test_schema_lists_the_backends(mock_backend):
    backend = _Config.model_json_schema()["properties"]["backend"]
    assert {"type": "string", "enum": [REFERENCE, "mockbe"]} in backend["anyOf"]


def test_schema_of_a_nested_config_builds(mock_backend):
    class _Outer(BaseConfig):
        """Holds a nested config.

        Attributes:
            inner (_Config): The nested config.
        """

        inner: _Config = ConfigField(default_factory=_Config, title="Inner", description="Nested config.")

    schema = _Outer.model_json_schema()
    nested = schema["$defs"]["_Config"]["properties"]["backend"]
    assert {"type": "string", "enum": [REFERENCE, "mockbe"]} in nested["anyOf"]


# ── Registry ─────────────────────────────────────────────────────────────────


class _Input(BaseToolInput):
    """Input of the registry tests."""

    value: int = Field(description="A number.")


class _Output(MockToolOutputBase):
    """Output of the registry tests."""

    doubled: int = Field(description="Twice the input.")


class _CpuConfig(BaseConfig):
    """A CPU config implementing the mock backend."""

    available_backends = (REFERENCE, "mockbe")


@pytest.fixture
def clean_registry():
    """Restore the tool registry after a test registers its own tools."""
    original = ToolRegistry._registry.copy()
    yield ToolRegistry
    # Registration stamps tool_key on the config class; unstamp the classes this test registered.
    for key in ToolRegistry._registry.keys() - original.keys():
        if "tool_key" in vars(config_class := ToolRegistry._registry[key].config_model):
            delattr(config_class, "tool_key")
    ToolRegistry._registry = original


def _register(registry, key, config_class, *, uses_gpu=False, fail=False, calls=None, cacheable=False):
    @registry.register(
        key=key,
        label=key,
        category="test",
        input_class=_Input,
        config_class=config_class,
        output_class=_Output,
        description="A test tool.",
        uses_gpu=uses_gpu,
        cacheable=cacheable,
    )
    def run(inputs: _Input, config, instance=None) -> _Output:
        if calls is not None:
            calls.append(config.backend)
        if fail:
            raise RuntimeError("boom")
        return _Output(doubled=inputs.value * 2)

    return registry.get(key)


@pytest.fixture
def cpu_backend(mock_backend):
    """``mockbe`` running on cpu, so in-process test tools can resolve to it."""
    mock_backend["register"](supported_devices=frozenset({"cpu"}))
    return mock_backend


def test_every_output_records_its_backend(clean_registry, cpu_backend, monkeypatch):
    calls: list[str | None] = []
    spec = _register(clean_registry, "backend-record-tool", _CpuConfig, calls=calls)
    assert spec.function(_Input(value=2), _CpuConfig()).backend == REFERENCE
    monkeypatch.setenv(BACKEND_ENV_VAR, "mockbe")
    assert spec.function(_Input(value=2), _CpuConfig()).backend == "mockbe"
    assert calls == [REFERENCE, "mockbe"]  # the tool sees the stamped backend


def test_error_output_records_its_backend(clean_registry, cpu_backend, monkeypatch):
    spec = _register(clean_registry, "backend-error-tool", _CpuConfig, fail=True)
    monkeypatch.setenv(_CAPTURE_ERRORS_ENV_VAR, "1")
    result = spec.function(_Input(value=2), _CpuConfig(backend="mockbe"))
    assert (result.success, result.backend) == (False, "mockbe")


def test_backends_never_share_a_cache_entry(clean_registry, cpu_backend, monkeypatch):
    calls: list[str | None] = []
    spec = _register(clean_registry, "backend-cache-tool", _CpuConfig, calls=calls, cacheable=True)
    token = _program_tool_cache.set(ToolCache())
    try:
        spec.function(_Input(value=2), _CpuConfig())
        monkeypatch.setenv(BACKEND_ENV_VAR, "mockbe")  # resolved per call, so keyed as mockbe
        spec.function(_Input(value=2), _CpuConfig())
        hit = spec.function(_Input(value=2), _CpuConfig(backend="mockbe"))
    finally:
        _program_tool_cache.reset(token)
    assert calls == [REFERENCE, "mockbe"]
    assert hit.backend == "mockbe"


def test_caller_config_is_left_unresolved(clean_registry, cpu_backend):
    spec = _register(clean_registry, "backend-copy-tool", _CpuConfig)
    config = _CpuConfig()
    spec.function(_Input(value=1), config)
    assert config.backend is None


def test_remote_call_on_another_backend_is_refused(clean_registry, mock_backend):
    spec = _register(clean_registry, "backend-remote-tool", _Config, uses_gpu=True)
    with pytest.raises(BackendUnavailableError, match="has no remote deployment"):
        spec.function(_Input(value=1), _Config(backend="mockbe", device="modal"))


def test_remote_device_resolves_reference_and_refuses_another_backend(mock_backend):
    assert _Config().resolve_execution("modal") == (REFERENCE, "modal")
    assert _Config(backend=REFERENCE).resolve_execution("modal") == (REFERENCE, "modal")
    with pytest.raises(BackendUnavailableError, match="has no remote deployment") as caught:
        _Config(backend="mockbe").resolve_execution("modal")
    assert caught.value.backend == "mockbe"


def test_mcp_remote_call_on_another_backend_is_refused(clean_registry, mock_backend):
    from proto_tools.mcp.tools import run_tool

    _register(clean_registry, "backend-mcp-remote-tool", _Config, uses_gpu=True)
    result = run_tool("backend-mcp-remote-tool", inputs={"value": 1}, config={"backend": "mockbe"}, device="modal")
    assert result["ok"] is False and result["not_supported_on"] == "modal"
    assert "has no remote deployment" in result["error"]


@fake_gpus(0)
def test_mcp_local_device_a_backend_cannot_use_is_reported(clean_registry, mock_backend):
    from proto_tools.mcp import tools as mcp_tools

    _register(clean_registry, "backend-mcp-local-tool", _Config, uses_gpu=True)
    result = mcp_tools.run_tool(
        "backend-mcp-local-tool", inputs={"value": 1}, config={"backend": "mockbe"}, device="local"
    )
    assert result["ok"] is False
    assert "backend 'mockbe' runs on cuda, not cpu" in result["error"], "the default fell back to cpu"


def test_mcp_applies_the_device_before_validating(clean_registry, mock_backend):
    from proto_tools.mcp.tools import run_tool

    mock_backend["register"](supported_devices=frozenset({"cpu"}))
    _register(clean_registry, "backend-mcp-cpu-backend-tool", _Config, uses_gpu=True)
    result = run_tool("backend-mcp-cpu-backend-tool", inputs={"value": 1}, config={"backend": "mockbe"}, device="modal")
    assert result["not_supported_on"] == "modal", "the remote refusal, not the GPU default, must decide"
    assert "has no remote deployment" in result["error"]


def test_mcp_call_answered_locally_is_not_refused_as_remote(clean_registry, mock_backend, monkeypatch):
    from proto_tools.mcp import tools as mcp_tools

    class _Redirect(_Config):
        """Answered in this process in its default mode, as an HTTP-backed search is."""

        def local_execution_reason(self, device: str) -> str | None:
            return "this mode is an HTTP call."

    mock_backend["register"](supported_devices=frozenset({"cpu", "cuda"}))
    spec = _register(clean_registry, "backend-mcp-redirect-tool", _Redirect, uses_gpu=True)
    seen: list[tuple[str | None, str]] = []

    def run_here(inputs, config):
        seen.append((config.backend, config.device))
        return _Output(doubled=inputs.value * 2)

    monkeypatch.setattr(spec, "function", run_here)
    result = mcp_tools.run_tool(
        "backend-mcp-redirect-tool", inputs={"value": 1}, config={"backend": "mockbe"}, device="modal"
    )
    assert result["ok"] is True and result["ran_on"] == "local"
    assert seen == [("mockbe", "gpu")], "a call answered here gets a local device, resolved by the registry"


def test_device_whitespace_is_stripped(mock_backend):
    assert _Config(device=" modal ").device == "modal"
    assert BaseConfig(device=" cpu ").device == "cpu"


# ── device="gpu" ─────────────────────────────────────────────────────────────


def test_gpu_request_resolves_to_this_machines_gpus(mock_backend, monkeypatch):
    install_fake_gpus(monkeypatch, 2)
    assert _Config(backend="mockbe").resolve_execution("gpu") == ("mockbe", "cuda")
    assert _Config(backend="mockbe").resolve_execution("gpu:1") == ("mockbe", "cuda:1")
    assert _ReferenceOnly().resolve_execution("gpux2") == (REFERENCE, "cudax2")
    install_fake_gpus(monkeypatch, 0)
    with pytest.raises(RuntimeError, match="needs a GPU, but none is visible"):
        _ReferenceOnly().resolve_execution("gpu")


def test_default_gpu_config_constructs_without_a_gpu(mock_backend, monkeypatch):
    count = install_fake_gpus(monkeypatch, 0, nvidia_smi=False)
    assert _Config(backend="mockbe").device == "gpu"
    count.assert_not_called()


@pytest.mark.parametrize(("gpus", "device"), [(0, "gpu"), (0, "gpux2"), (2, "gpu:2"), (2, "gpu:1")])
def test_explicit_gpu_config_constructs_without_probing_the_gpus(monkeypatch, gpus, device):
    inventory = install_fake_gpus(monkeypatch, gpus, nvidia_smi=False)
    assert _ReferenceOnly(device=device).device == device
    inventory.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_a_dumped_gpu_config_rebuilds_without_a_gpu(monkeypatch, explicit):
    config = _ReferenceOnly(device="gpu") if explicit else _ReferenceOnly()
    install_fake_gpus(monkeypatch, 0, nvidia_smi=False)
    assert _ReferenceOnly(**config.model_dump()).device == "gpu"


def test_gpu_request_is_refused_by_a_cpu_only_backend(mock_backend):
    mock_backend["register"](supported_devices=frozenset({"cpu"}))
    with pytest.raises(ValueError, match="runs on cpu, not a GPU"):
        _Config(backend="mockbe", device="gpu")


@fake_gpus(1)
def test_build_specific_marker_is_checked_against_the_resolved_kind(mock_backend):
    class _CudaBuildGap(GPUToolConfig):
        """``mockbe`` lacks bf16 on its cuda build only."""

        available_backends = (REFERENCE, "mockbe")

        precision: str = ConfigField(
            default="fp32",
            title="Precision",
            description="Compute precision.",
            backend_incompatible_values={"mockbe:cuda": ("bf16",)},
        )

    mock_backend["register"](supported_devices=frozenset({"cpu", "cuda"}))
    config = _CudaBuildGap(backend="mockbe", precision="bf16")
    with pytest.raises(BackendUnavailableError, match="'mockbe' on cuda"):
        config.resolve_execution("gpu")
    assert config.resolve_execution("cpu") == ("mockbe", "cpu")


class _Default(GPUToolConfig):
    """A GPU config with the default cpu advice."""


class _Quiet(GPUToolConfig):
    """A GPU config small enough for cpu."""

    def cpu_warning(self) -> str | None:
        return None


class _Sized(GPUToolConfig):
    """A GPU config whose cpu advice depends on a setting.

    Attributes:
        size (str): ``"small"`` runs fine on cpu.
    """

    size: str = ConfigField(default="large", title="Size", description="Model size.")

    def cpu_warning(self) -> str | None:
        return None if self.size == "small" else f"size={self.size!r} is slow on cpu; use size='small'"


_DEFAULT_ADVICE = "a GPU is recommended; use device='gpu' or 'modal'"


@pytest.fixture
def cpu_notices(caplog):
    """Capture the cpu notices this test logs (the root conftest forgets earlier ones)."""
    caplog.set_level(logging.INFO, logger="proto_tools.tools.tool_registry")
    return caplog


def _register_device_probe(registry, key, config_class, *, gpu_only=False) -> list[str]:
    seen: list[str] = []

    @registry.register(
        key=key,
        label=key,
        category="test",
        input_class=_Input,
        config_class=config_class,
        output_class=_Output,
        description="A test tool.",
        uses_gpu=True,
        gpu_only=gpu_only,
    )
    def run(inputs: _Input, config, instance=None) -> _Output:
        seen.append(config.device)
        return _Output(doubled=inputs.value * 2)

    return seen


@fake_gpus(2)
def test_gpu_device_reaches_the_tool_resolved(clean_registry, cpu_notices):
    seen = _register_device_probe(clean_registry, "gpu-default-tool", _Default)
    config = _Default()
    clean_registry.get("gpu-default-tool").function(_Input(value=1), config)
    assert seen == ["cuda"]
    assert config.device == "gpu", "the caller's config keeps its request"
    assert "cpu" not in cpu_notices.text


@pytest.mark.parametrize(
    ("config_class", "settings", "advice"),
    [
        (_Default, {}, _DEFAULT_ADVICE),
        (_Quiet, {}, None),
        (_Sized, {}, "size='large' is slow on cpu; use size='small'"),
        (_Sized, {"size": "small"}, None),
    ],
)
@fake_gpus(2)
def test_explicit_cpu_runs_with_the_configs_advice(clean_registry, cpu_notices, config_class, settings, advice):
    seen = _register_device_probe(clean_registry, "cpu-advice-tool", config_class)
    for _ in range(2):
        clean_registry.get("cpu-advice-tool").function(_Input(value=1), config_class(device="cpu", **settings))
    assert seen == ["cpu", "cpu"]
    notices = [r.getMessage() for r in cpu_notices.records if "runs on cpu" in r.getMessage()]
    assert notices == ([] if advice is None else [f"cpu-advice-tool runs on cpu as requested: {advice}"])


@pytest.mark.parametrize(
    ("config_class", "level", "message"),
    [
        (_Default, "WARNING", f"No GPU detected. Attempting to run on CPU. {_DEFAULT_ADVICE}"),
        (_Quiet, "INFO", "No GPU detected. Running on CPU."),
    ],
)
@fake_gpus(0)
def test_no_gpu_default_falls_back_to_cpu(clean_registry, cpu_notices, config_class, level, message):
    seen = _register_device_probe(clean_registry, "gpu-fallback-tool", config_class)
    for _ in range(2):
        clean_registry.get("gpu-fallback-tool").function(_Input(value=1), config_class())
    assert seen == ["cpu", "cpu"]
    assert [(r.levelname, r.getMessage()) for r in cpu_notices.records if "No GPU" in r.getMessage()] == [
        (level, f"gpu-fallback-tool: {message}")
    ]


class _Preprocessing(GPUToolConfig):
    """A GPU config that records each preprocess."""

    def preprocess(self, inputs):
        _PREPROCESSED.append(inputs.value)
        return inputs


_PREPROCESSED: list[int] = []


@pytest.mark.parametrize(
    ("gpus", "device", "error", "match"),
    [
        (0, "gpu", RuntimeError, "needs a GPU, but none is visible"),
        (0, "gpux2", RuntimeError, "needs a GPU"),
        (2, "gpu:2", ValueError, "names GPU 2, but only 2 are visible"),
    ],
)
def test_unsatisfiable_explicit_gpu_fails_when_called_before_any_work(
    clean_registry, cpu_notices, monkeypatch, gpus, device, error, match
):
    seen = _register_device_probe(clean_registry, "explicit-gpu-tool", _Preprocessing)
    _PREPROCESSED.clear()
    install_fake_gpus(monkeypatch, gpus, nvidia_smi=False)
    with pytest.raises(error, match=match):
        clean_registry.get("explicit-gpu-tool").function(_Input(value=1), _Preprocessing(device=device))
    assert (seen, _PREPROCESSED) == ([], []), "neither preprocess nor the tool ran"
    assert "No GPU detected" not in cpu_notices.text, "an explicit gpu never falls back"


@fake_gpus(0)
def test_gpu_only_tool_refuses_the_cpu_fallback(clean_registry, cpu_notices):
    seen = _register_device_probe(clean_registry, "gpu-only-fallback-tool", _Quiet, gpu_only=True)
    with pytest.raises(ValueError, match="is gpu_only and needs a GPU, but none is visible"):
        clean_registry.get("gpu-only-fallback-tool").function(_Input(value=1), _Quiet())
    assert seen == []


@fake_gpus(0, nvidia_smi=True)
def test_cpu_fallback_probes_the_gpus_once_per_call(clean_registry, cpu_notices):
    from proto_tools.utils.device import _GPU_DETECT_RETRIES

    seen = _register_device_probe(clean_registry, "gpu-probe-once-tool", _Default)
    with patch("proto_tools.utils.device.time.sleep") as sleep:
        clean_registry.get("gpu-probe-once-tool").function(_Input(value=1), _Default())
    assert seen == ["cpu"]
    assert sleep.call_count == _GPU_DETECT_RETRIES, "one cold-start retry window per call"


@fake_gpus(0)
def test_refused_cpu_fallback_logs_nothing(clean_registry, cpu_notices, mock_backend):
    seen = _register_device_probe(clean_registry, "refused-fallback-tool", _Config)
    with pytest.raises(BackendUnavailableError):
        clean_registry.get("refused-fallback-tool").function(_Input(value=1), _Config(backend="mockbe"))
    assert "No GPU detected" not in cpu_notices.text, "a refused call does not announce a cpu run"
    clean_registry.get("refused-fallback-tool").function(_Input(value=1), _Config())
    assert seen == ["cpu"]
    assert cpu_notices.text.count("No GPU detected. Attempting to run on CPU.") == 1


class _AnsweredHere(GPUToolConfig):
    """A GPU config whose remote calls are answered in this process."""

    def local_execution_reason(self, device: str) -> str | None:
        return "it calls an HTTP API."


def test_remote_call_answered_here_gives_no_cpu_advice(clean_registry, cpu_notices):
    seen = _register_device_probe(clean_registry, "answered-here-tool", _AnsweredHere)
    clean_registry.get("answered-here-tool").function(_Input(value=1), _AnsweredHere(device="modal"))
    assert seen == ["cpu"]
    assert "runs on cpu as requested" not in cpu_notices.text
