"""tests/tool_infra_tests/test_device_manager/conftest.py.

Shared fixtures for DeviceManager tests.
"""

import pytest

from proto_tools.utils.device_manager import DeviceManager
from tests._gpu_mocks import install_fake_gpus


@pytest.fixture
def device_manager(monkeypatch):
    """Create a fresh DeviceManager on a fake 2-GPU machine, not in Exclusive_Process mode."""
    install_fake_gpus(monkeypatch, 2)
    DeviceManager.reset_instance()
    dm = DeviceManager.get_instance()
    yield dm
    DeviceManager.reset_instance()


@pytest.fixture
def no_gpus_manager(monkeypatch):
    """Create a DeviceManager on a fake CPU host with no GPU and no nvidia-smi, so it skips the cold-start retry."""
    install_fake_gpus(monkeypatch, 0)
    DeviceManager.reset_instance()
    dm = DeviceManager.get_instance()
    yield dm
    DeviceManager.reset_instance()


@pytest.fixture
def device_manager_1gpu(monkeypatch):
    """Create a fresh DeviceManager on a fake 1-GPU machine, not in Exclusive_Process mode."""
    install_fake_gpus(monkeypatch, 1)
    DeviceManager.reset_instance()
    dm = DeviceManager.get_instance()
    yield dm
    DeviceManager.reset_instance()


@pytest.fixture
def mock_callback():
    """Create a mock eviction callback that tracks calls."""
    calls = []

    def callback(action: str) -> None:
        calls.append(action)

    callback.calls = calls  # Attach calls list for inspection
    return callback
