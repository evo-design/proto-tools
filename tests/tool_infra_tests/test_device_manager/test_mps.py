"""Tests for DeviceManager on the Apple GPU (``mps:0``): leasing, sharing, managed devices and status."""

import pytest

from proto_tools.utils.device_manager import DeviceManager
from tests._gpu_mocks import install_fake_gpus


@pytest.fixture(autouse=True)
def _fresh_device_manager():
    """Every test builds its own DeviceManager, after setting up its fake machine."""
    DeviceManager.reset_instance()
    yield
    DeviceManager.reset_instance()


@pytest.fixture
def mac_manager(monkeypatch):
    """A DeviceManager on a fake Apple silicon Mac: one Apple GPU, no NVIDIA GPU."""
    install_fake_gpus(monkeypatch, 0, mps=1)
    return DeviceManager.get_instance()


def _recorder():
    """An eviction callback that records the actions it receives."""
    calls: list[str] = []

    def callback(action: str) -> None:
        calls.append(action)

    callback.calls = calls
    return callback


# ── Allocation ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("device", ["mps", "mps:0"])
def test_mps_request_allocates_mps0(mac_manager, device):
    assert mac_manager.request_device("tool", "A", device, eviction_callback=_recorder()) == "mps:0"


def test_mps_is_exclusive_by_default(mac_manager):
    """A second worker on mps:0 evicts the first, as on a cuda device."""
    first = _recorder()
    mac_manager.request_device("tool", "A", "mps", eviction_callback=first)
    assert mac_manager.request_device("tool", "B", "mps", eviction_callback=_recorder()) == "mps:0"
    assert first.calls == ["shutdown"]
    assert set(mac_manager.get_device_status()["allocations"]) == {"B"}


def test_allow_multi_device_shares_mps0(monkeypatch):
    """BIO_TOOLS_ALLOW_MULTI_DEVICE shares mps:0, and an mps-only host never escalates it away."""
    install_fake_gpus(monkeypatch, 0, mps=1)
    monkeypatch.setenv("BIO_TOOLS_ALLOW_MULTI_DEVICE", "true")
    dm = DeviceManager.get_instance()
    first = _recorder()
    assert dm.request_device("tool", "A", "mps", eviction_callback=first) == "mps:0"
    assert dm.request_device("tool", "B", "mps", eviction_callback=_recorder()) == "mps:0"
    assert first.calls == []
    assert dm._allow_multiple_per_device
    assert not dm.pins_gpu_workers


def test_mpsx2_cannot_be_allocated(mac_manager):
    with pytest.raises(RuntimeError, match="Cannot allocate 2 GPUs"):
        mac_manager.request_device("tool", "A", "mpsx2", eviction_callback=_recorder())


def test_general_mps_request_replaces_a_cuda_allocation(monkeypatch):
    """A general request matches an existing allocation only of the same kind."""
    install_fake_gpus(monkeypatch, 1, mps=1)
    dm = DeviceManager.get_instance()
    assert dm.request_device("tool", "A", "cuda", eviction_callback=_recorder()) == "cuda:0"
    assert dm.request_device("tool", "A", "mps", eviction_callback=_recorder()) == "mps:0"


@pytest.mark.parametrize(
    ("mps", "hidden", "match"),
    [
        (0, None, r"no GPUs visible \(this machine has no mps device\)"),
        (1, "mps", r"no GPUs visible \(PROTO_HIDDEN_ACCELERATORS=mps\)"),
    ],
)
def test_no_visible_mps_is_refused_without_cuda_advice(monkeypatch, mps, hidden, match):
    install_fake_gpus(monkeypatch, 2, mps=mps)
    if hidden is not None:
        monkeypatch.setenv("PROTO_HIDDEN_ACCELERATORS", hidden)
    with pytest.raises(RuntimeError, match=match) as excinfo:
        DeviceManager.get_instance().request_device("tool", "A", "mps", eviction_callback=_recorder())
    assert "nvidia-smi" not in str(excinfo.value)
    assert "CUDA_VISIBLE_DEVICES" not in str(excinfo.value)


def test_move_to_generic_mps(mac_manager):
    mac_manager.request_device("tool", "A", "cpu", eviction_callback=_recorder())
    moves: list[str] = []
    assert mac_manager.move_to_device("A", "mps", worker_callback=moves.append) == "mps:0"
    assert moves == ["mps:0"]


# ── Leases ───────────────────────────────────────────────────────────────────


def test_mps_lease_waits_for_a_held_lease(mac_manager):
    with mac_manager.lease("tool", "mps") as held:
        assert held == "mps:0"
        with pytest.raises(TimeoutError, match="Timed out waiting for GPU"), mac_manager.lease("tool", "mps", 0.05):
            pass


# ── Managed devices and status ───────────────────────────────────────────────


def test_managed_devices_take_kind_prefixes(monkeypatch):
    """A bare index is cuda; kind:N names any kind; each kind's pool holds only its own."""
    install_fake_gpus(monkeypatch, 2, mps=1)
    monkeypatch.setenv("BIO_TOOLS_MANAGED_DEVICES", "1, mps:0")
    dm = DeviceManager.get_instance()
    assert dm._managed_devices == ["cuda:1", "mps:0"]
    assert dm._get_available_devices("cuda") == ["cuda:1"]
    assert dm._get_available_devices("mps") == ["mps:0"]
    assert dm.get_device_status()["available_devices"] == ["cuda:1", "mps:0"]


def test_managed_devices_must_be_visible(mac_manager):
    with pytest.raises(ValueError, match=r"BIO_TOOLS_MANAGED_DEVICES has invalid device\(s\)"):
        mac_manager.configure(managed_devices=["mps:1"])
