"""tests/tool_infra_tests/test_device_manager/test_configuration.py.

Tests for DeviceManager configuration and device pool discovery.
"""

import pytest

from proto_tools.utils.device_manager import DeviceManager, OffloadStrategy
from tests._gpu_mocks import fake_gpus

# ── Configuration tests ────────────────────────────────────────────────────


# Not Exclusive_Process, whose auto-escalation would override allow_multiple
@fake_gpus(3)
def test_env_var_overrides(monkeypatch):
    """Test environment variable configuration overrides."""
    DeviceManager.reset_instance()

    monkeypatch.setenv("BIO_TOOLS_MANAGED_DEVICES", "cuda:0,cuda:1,cuda:2")
    monkeypatch.setenv("BIO_TOOLS_OFFLOAD_STRATEGY", "restart")
    monkeypatch.setenv("BIO_TOOLS_ALLOW_MULTI_DEVICE", "true")
    dm = DeviceManager.get_instance()

    assert dm._managed_devices == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
    ], "Should parse managed devices from env"
    assert dm._offload_strategy == OffloadStrategy.RESTART, "Should parse offload strategy from env"
    assert dm._allow_multiple_per_device is True, "Should parse allow_multiple from env"

    DeviceManager.reset_instance()


@fake_gpus(3)
def test_env_var_managed_devices_mixed_format(monkeypatch):
    """Test that BIO_TOOLS_MANAGED_DEVICES accepts mixed formats."""
    DeviceManager.reset_instance()

    monkeypatch.setenv("BIO_TOOLS_MANAGED_DEVICES", "0,cuda:1,2")
    dm = DeviceManager.get_instance()

    # All should be normalized to cuda:N format
    assert dm._managed_devices == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
    ], "Should normalize mixed formats to cuda:N"

    DeviceManager.reset_instance()


# ── Device pool discovery tests ────────────────────────────────────────────


def test_auto_detect_devices(device_manager):
    """Test automatic GPU detection (2 GPUs mocked)."""
    devices = device_manager._get_available_devices()
    assert devices == ["cuda:0", "cuda:1"], "Should auto-detect both mocked GPUs"


def test_managed_devices_override(device_manager):
    """Test explicit managed_devices configuration."""
    device_manager.configure(managed_devices=["cuda:1"])
    devices = device_manager._get_available_devices()
    assert devices == ["cuda:1"], "Should only manage explicitly configured devices"


@fake_gpus(2)
def test_managed_devices_validation_invalid_device(monkeypatch):
    """Test that specifying invalid devices in BIO_TOOLS_MANAGED_DEVICES raises ValueError."""
    DeviceManager.reset_instance()

    # Try to configure more devices than available (only 2 GPUs exist: cuda:0, cuda:1)
    monkeypatch.setenv("BIO_TOOLS_MANAGED_DEVICES", "cuda:0,cuda:1,cuda:2")
    dm = DeviceManager.get_instance()
    with pytest.raises(ValueError, match=r"BIO_TOOLS_MANAGED_DEVICES has invalid device\(s\)"):
        dm._get_available_devices()

    DeviceManager.reset_instance()


@fake_gpus(0)
def test_managed_devices_validation_no_gpus(monkeypatch):
    """Test that specifying devices when no GPUs exist raises ValueError."""
    DeviceManager.reset_instance()

    monkeypatch.setenv("BIO_TOOLS_MANAGED_DEVICES", "cuda:0")
    dm = DeviceManager.get_instance()
    with pytest.raises(ValueError, match="no GPUs are available"):
        dm._get_available_devices()

    DeviceManager.reset_instance()


# ── Exclusive_Process auto-escalation ──────────────────────────────────────


@fake_gpus(1, exclusive=True)
def test_exclusive_process_env_var_allow_multi_device_overridden(monkeypatch):
    """BIO_TOOLS_ALLOW_MULTI_DEVICE=true gets force-disabled under Exclusive_Process."""
    DeviceManager.reset_instance()
    monkeypatch.setenv("BIO_TOOLS_ALLOW_MULTI_DEVICE", "true")
    dm = DeviceManager.get_instance()
    assert dm._allow_multiple_per_device is False, (
        "BIO_TOOLS_ALLOW_MULTI_DEVICE=true must not survive Exclusive_Process auto-escalation"
    )
    DeviceManager.reset_instance()


@fake_gpus(1, exclusive=True)
def test_exclusive_process_eviction_fires_after_auto_disable():
    """End-to-end: requesting cuda twice with allow_multiple=True actually evicts.

    Without the auto-disable, the second request would silently coexist with
    the first allocation (the bug). With the auto-disable, the first allocation
    is shut down via the RESTART eviction callback before the second succeeds.
    """
    DeviceManager.reset_instance()
    dm = DeviceManager.get_instance()
    dm.configure(allow_multiple_per_device=True)

    evicted: list[str] = []

    def first_cb(action: str) -> None:
        evicted.append(action)

    def second_cb(action: str) -> None:
        pass

    dm.request_device("alphafold2", "alphafold2", device="cuda", eviction_callback=first_cb)
    dm.request_device("ablang", "ablang", device="cuda", eviction_callback=second_cb)

    assert evicted == ["shutdown"], (
        f"Expected RESTART eviction of first worker before second allocation, got {evicted!r}"
    )
    assert "alphafold2" not in dm._allocations, "First allocation must be removed by eviction"
    assert "ablang" in dm._allocations, "Second allocation must take the device"
    DeviceManager.reset_instance()
