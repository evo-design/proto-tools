"""tests/tool_infra_tests/test_incompatible_inputs.py.

Universal call-level validation (``BaseConfig.invalid_input_reason``) and backend/device-specific
input refusals (``BaseConfig.incompatible_input_reason``), checked before backend resolution or
batch dispatch. A worker skips both checks, since the entry point that sent the call already ran
them.

A throwaway ``mockbe`` backend (``tests/_mock_backend.py``) stands in for a real one, so no toolkit
is involved.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import pytest
from pydantic import Field

import proto_tools.backends as backends
from proto_tools.backends import (
    BACKEND_ENV_VAR,
    REFERENCE,
    BackendDevices,
    BackendUnavailableError,
    IncompatibleInputError,
    NoCompatibleBackendError,
    NoVisibleDeviceError,
)
from proto_tools.mcp import tools as impl
from proto_tools.tools.tool_registry import ToolRegistry, tool
from proto_tools.utils import BaseToolInput, ConfigField, GPUToolConfig
from proto_tools.utils.entry_checks import entry_checks_skipped
from tests._gpu_mocks import fake_gpus
from tests._mock_backend import MOCKBE, MOCKBE_SPEC, MOCKBE_STATE
from tests.tool_infra_tests.test_export_functionality import MockToolOutputBase

# What the stand-in rule refuses, as a residue a build tokenises wrongly stands in for anything else.
_REFUSED_ITEM = "bad"
_UNIVERSALLY_INVALID_ITEM = "never"


class _Input(BaseToolInput):
    """A batch of items, one of which a backend may refuse."""

    items: list[str] = Field(default_factory=lambda: ["ok"], description="Items to process")


class _Output(MockToolOutputBase):
    """Outputs for the stand-in tool."""

    processed: list[str] = Field(default_factory=list, description="Items processed")


class _Config(GPUToolConfig):
    """A GPU config whose ``mockbe`` backend cannot process ``_REFUSED_ITEM`` on cuda."""

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, MOCKBE: {"cpu", "cuda"}}

    strict_mode: bool = ConfigField(default=False, title="Strict Mode", description="Refuse invalid items everywhere")

    def invalid_input_reason(self, inputs: BaseToolInput) -> str | None:
        """Refuse ``_UNIVERSALLY_INVALID_ITEM`` when ``strict_mode`` is set, regardless of backend or device."""
        assert isinstance(inputs, _Input)
        if self.strict_mode and _UNIVERSALLY_INVALID_ITEM in inputs.items:
            return f"item {_UNIVERSALLY_INVALID_ITEM!r} is invalid in strict_mode"
        return super().invalid_input_reason(inputs)

    def incompatible_input_reason(self, inputs: BaseToolInput, backend: str, device: str) -> str | None:
        """Refuse ``_REFUSED_ITEM`` on mockbe's cuda build, which is where the stand-in rule bites."""
        assert isinstance(inputs, _Input)
        if backend == MOCKBE and device.startswith("cuda") and _REFUSED_ITEM in inputs.items:
            return f"an item of {_REFUSED_ITEM!r} is not implemented for backend {MOCKBE!r} on {device!r}"
        return super().incompatible_input_reason(inputs, backend, device)


class _AcceleratorOnlyMockbeConfig(GPUToolConfig):
    """Like ``_Config``, but ``mockbe`` runs on ``mps`` only (no cpu build), mirroring colabfold:mps."""

    supported_backend_devices: ClassVar[BackendDevices] = {REFERENCE: {"cpu", "cuda"}, MOCKBE: {"mps"}}

    def incompatible_input_reason(self, inputs: BaseToolInput, backend: str, device: str) -> str | None:
        assert isinstance(inputs, _Input)
        if backend == MOCKBE and device.startswith("mps") and _REFUSED_ITEM in inputs.items:
            return f"an item of {_REFUSED_ITEM!r} is not implemented for backend {MOCKBE!r} on {device!r}"
        return super().incompatible_input_reason(inputs, backend, device)


@pytest.fixture
def mock_backend(monkeypatch):
    """Reset ``mockbe`` and make it the backend preferred on this platform, so it is tried first."""
    monkeypatch.setitem(
        backends._BACKENDS, MOCKBE, dataclasses.replace(MOCKBE_SPEC, preferred_on=frozenset({backends.platform_key()}))
    )
    monkeypatch.setitem(MOCKBE_STATE, "reason", None)
    monkeypatch.delenv(BACKEND_ENV_VAR, raising=False)
    return MOCKBE_STATE


@pytest.fixture
def probe_tool():
    """A ``uses_gpu`` tool with the rule; yields its key and the batches that really ran."""
    key, ran = "incompatible-input-probe", []

    @tool(
        key=key,
        label="Input Rule Probe",
        category="testing",
        input_class=_Input,
        config_class=_Config,
        output_class=_Output,
        description="Stand-in tool for input-rule tests",
        uses_gpu=True,
        example_input=_Input,
    )
    def _run(inputs: _Input, config: _Config, instance: Any = None) -> _Output:
        ran.append(inputs.items)
        return _Output(processed=inputs.items)

    yield key, ran
    ToolRegistry._registry.pop(key, None)


# ── Resolution ───────────────────────────────────────────────────────────────


@fake_gpus(1)
def test_a_refused_candidate_is_passed_over(mock_backend, probe_tool):
    """With no explicit backend the call falls through to one that can run it."""
    key, ran = probe_tool
    out = ToolRegistry.get(key).function(_Input(items=[_REFUSED_ITEM]), _Config(device="cuda"))
    assert out.backend == REFERENCE
    assert ran == [[_REFUSED_ITEM]]
    # The same call without the refused item does take mockbe, so the fall-through above is the rule's doing.
    assert ToolRegistry.get(key).function(_Input(items=["ok"]), _Config(device="cuda")).backend == MOCKBE


@fake_gpus(1)
def test_every_candidate_refusing_names_them_all(mock_backend, probe_tool, monkeypatch):
    """When no backend can run the call, each one's reason is in the error."""
    monkeypatch.setitem(MOCKBE_STATE, "reason", None)
    key, ran = probe_tool
    config = _Config(device="cuda")
    # Reference refuses the item too, so both candidates are out and neither can be fallen back to.
    monkeypatch.setattr(
        type(config),
        "incompatible_input_reason",
        lambda self, inputs, backend, device: f"backend {backend!r} refuses this batch",
    )
    with pytest.raises(NoCompatibleBackendError) as exc:
        ToolRegistry.get(key).function(_Input(items=[_REFUSED_ITEM]), config)
    assert set(exc.value.errors) == {MOCKBE, REFERENCE}
    assert all(isinstance(error, IncompatibleInputError) for error in exc.value.errors.values())
    assert ran == []


@fake_gpus(1)
def test_resolution_without_inputs_applies_no_input_rule():
    """Asked in the abstract, with no call in hand, the rule has nothing to judge."""
    assert _Config(backend=MOCKBE, device="cuda").resolve_execution("cuda", cpu_fallback=False).backend == MOCKBE


@fake_gpus(1)
def test_the_rule_is_asked_about_the_device_the_call_resolves_to(probe_tool):
    """``device="gpu"`` reaches the rule as the concrete device it resolved to, not as "gpu"."""
    key, ran = probe_tool
    with pytest.raises(IncompatibleInputError, match=r"on 'cuda'"):
        ToolRegistry.get(key).function(_Input(items=[_REFUSED_ITEM]), _Config(backend=MOCKBE, device="gpu"))
    assert ran == []


@pytest.mark.parametrize("backend", [MOCKBE, None], ids=["explicit", "unnamed"])
@fake_gpus(0, mps=1)
def test_an_input_refusal_on_the_default_device_never_falls_back_to_cpu(mock_backend, backend):
    """Once a backend placed on a GPU refuses the inputs, the call reports that instead of retrying cpu.

    An explicit backend raises ``IncompatibleInputError`` itself, not the ``IncompatibleDeviceError`` cpu
    would give. With none named, every candidate's refusal is reported and ``reference`` does not run on cpu.
    """
    key = "incompatible-input-mps-probe"
    ran: list[list[str]] = []

    @tool(
        key=key,
        label="MPS Input Rule Probe",
        category="testing",
        input_class=_Input,
        config_class=_AcceleratorOnlyMockbeConfig,
        output_class=_Output,
        description="Stand-in tool for cpu_fallback input-refusal tests",
        uses_gpu=True,
        example_input=_Input,
    )
    def _run(inputs: _Input, config: _AcceleratorOnlyMockbeConfig, instance: Any = None) -> _Output:
        ran.append(inputs.items)
        return _Output(processed=inputs.items)

    try:
        with pytest.raises(BackendUnavailableError) as caught:
            ToolRegistry.get(key).function(_Input(items=[_REFUSED_ITEM]), _AcceleratorOnlyMockbeConfig(backend=backend))
    finally:
        ToolRegistry._registry.pop(key, None)
    assert ran == []
    if backend is not None:
        assert isinstance(caught.value, IncompatibleInputError)
    else:
        assert isinstance(caught.value, NoCompatibleBackendError)
        assert isinstance(caught.value.errors[MOCKBE], IncompatibleInputError)
        assert isinstance(caught.value.errors[REFERENCE], NoVisibleDeviceError)


# ── Universal call-level validation (invalid_input_reason) ───────────────────


@fake_gpus(0)
def test_invalid_input_reason_runs_once_before_resolution_preprocess_and_remote_dispatch(probe_tool, monkeypatch):
    """Call-level validation fails fast with plain ``ValueError`` before resolution, preprocess, or remote dispatch."""
    import proto_tools.modal as modal_module

    calls = 0
    original = _Config.invalid_input_reason

    def spy_invalid(self: _Config, inputs: BaseToolInput) -> str | None:
        nonlocal calls
        calls += 1
        return original(self, inputs)

    monkeypatch.setattr(_Config, "invalid_input_reason", spy_invalid)
    monkeypatch.setattr(
        _Config, "resolve_execution", lambda *a, **k: pytest.fail("resolve_execution ran despite invalid_input_reason")
    )
    monkeypatch.setattr(
        _Config, "preprocess", lambda *a, **k: pytest.fail("preprocess ran despite invalid_input_reason")
    )
    monkeypatch.setattr(modal_module, "dispatch_to_modal", lambda *a, **k: pytest.fail("remote dispatch ran"))
    monkeypatch.setenv("PROTO_CAPTURE_ERRORS", "1")

    key, ran = probe_tool
    for config in (_Config(strict_mode=True), _Config(strict_mode=True, device="modal")):
        calls = 0
        with pytest.raises(ValueError, match=r"item 'never' is invalid in strict_mode") as exc:
            ToolRegistry.get(key).function(_Input(items=[_UNIVERSALLY_INVALID_ITEM]), config)
        assert not isinstance(exc.value, BackendUnavailableError)
        assert calls == 1
    assert ran == []


@pytest.mark.parametrize(
    ("item", "config", "error"),
    [
        (_UNIVERSALLY_INVALID_ITEM, {"strict_mode": True}, "item 'never' is invalid in strict_mode"),
        (_REFUSED_ITEM, {"backend": MOCKBE, "device": "cuda"}, "is not implemented for backend"),
    ],
    ids=["invalid", "incompatible"],
)
@pytest.mark.parametrize("device", ["local", "modal"])
@fake_gpus(1)
def test_mcp_run_tool_refuses_on_both_branches(probe_tool, monkeypatch, device, item, config, error):
    """The remote branch of ``_dispatch`` never reaches the wrapper, so the MCP asks both rules for itself."""
    import proto_tools.modal.client as modal_client

    monkeypatch.setattr(modal_client, "dispatch_to_modal", lambda *a, **k: pytest.fail("dispatched despite the rule"))
    monkeypatch.setattr("proto_tools.modal.tool_map.TOOL_MAP", {probe_tool[0]: _gpu_entry()}, raising=False)
    key, ran = probe_tool
    answer = impl.run_tool(key, inputs={"items": [item]}, config=config, device=device)
    assert answer["ok"] is False
    assert error in answer["error"]
    assert "not_supported_on" not in answer
    assert ran == []


# ── Remote dispatch ──────────────────────────────────────────────────────────


@fake_gpus(0)
def test_the_refusal_precedes_remote_dispatch(probe_tool, monkeypatch):
    """A remote device never receives a call the rule refuses, and the batch is never split."""
    import proto_tools.modal as modal_module

    dispatched: list[Any] = []
    monkeypatch.setattr(modal_module, "dispatch_to_modal", lambda *a, **k: dispatched.append(a))
    monkeypatch.setattr(modal_module, "dispatch_batch_to_modal", lambda *a, **k: dispatched.append(a))
    # The container binds cuda, which is what the rule refuses; the caller's "modal" is not a device.
    monkeypatch.setattr("proto_tools.modal.tool_map.TOOL_MAP", {probe_tool[0]: _gpu_entry()}, raising=False)
    key, ran = probe_tool
    with pytest.raises(IncompatibleInputError):
        ToolRegistry.get(key).function(_Input(items=[_REFUSED_ITEM]), _Config(backend=MOCKBE, device="modal"))
    assert (dispatched, ran) == ([], [])


def _gpu_entry() -> Any:
    """A ``TOOL_MAP`` entry for a tool served by a GPU container."""
    from proto_tools.modal.tool_map import ToolEntry

    return ToolEntry("proto-tools-probe", "ProbeService", "run", True)


# ── Workers ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("item", "settings"),
    [(_REFUSED_ITEM, {"backend": MOCKBE}), (_UNIVERSALLY_INVALID_ITEM, {"strict_mode": True})],
    ids=["incompatible", "invalid"],
)
@fake_gpus(1)
def test_a_worker_skips_the_checks(probe_tool, item, settings):
    """A worker runs the call it was sent; a deterministic refusal there would only be retried."""
    key, ran = probe_tool
    call = ToolRegistry.get(key).function
    with entry_checks_skipped():
        out = call(_Input(items=[item]), _Config(device="cuda", **settings))
    assert (out.processed, ran) == ([item], [[item]])
    # Outside that scope the same call is still refused.
    with pytest.raises(ValueError, match=r"is not implemented for backend|is invalid in strict_mode"):
        call(_Input(items=[item]), _Config(device="cuda", **settings))
    assert ran == [[item]]
