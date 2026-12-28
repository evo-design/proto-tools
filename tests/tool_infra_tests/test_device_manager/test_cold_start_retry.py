"""Cold-start GPU-detection retry (GPU container readiness race).

On a freshly-scheduled GPU container, ``nvidia-smi`` can transiently report
0 GPUs before the driver is ready. DeviceManager re-polls a few times before
declaring "no GPUs visible" — but only when nvidia-smi exists, so a real CPU host
still fails fast.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from proto_tools.utils.device_manager import _GPU_DETECT_RETRIES, DeviceManager
from tests._gpu_mocks import install_fake_gpus


@contextmanager
def _manager_on(
    monkeypatch: pytest.MonkeyPatch, cuda: int | Callable[[], int], nvidia_smi: bool | None = None
) -> Iterator[tuple[DeviceManager, MagicMock]]:
    """A fresh DeviceManager built on a fake machine, with the retry's sleep mocked out."""
    install_fake_gpus(monkeypatch, cuda, nvidia_smi=nvidia_smi)
    sleep = MagicMock()
    monkeypatch.setattr("proto_tools.utils.device_manager.time.sleep", sleep)
    DeviceManager.reset_instance()
    try:
        yield DeviceManager.get_instance(), sleep
    finally:
        DeviceManager.reset_instance()


def _ready_after_one_miss() -> Callable[[], int]:
    """A driver whose first query reports no GPU and every later one reports 2."""
    calls = {"n": 0}

    def count_gpus() -> int:
        calls["n"] += 1
        return 0 if calls["n"] == 1 else 2

    return count_gpus


def _noop_callback(action):  # eviction-callback interface
    return None


@pytest.mark.parametrize("device", ["cuda", "gpu"])
def test_transient_nvidia_smi_miss_recovers(monkeypatch, device):
    """GPU host: first detection returns 0, retry sees the GPU → allocation succeeds."""
    with _manager_on(monkeypatch, _ready_after_one_miss()) as (dm, sleep):
        allocated = dm.request_device("esmfold", "inst1", device=device, eviction_callback=_noop_callback)
    assert allocated.startswith("cuda:")
    sleep.assert_called()  # it retried rather than raising on the first 0


@pytest.mark.parametrize(
    ("device", "error", "match"),
    [("cuda", RuntimeError, "no GPUs visible"), ("gpu", ValueError, "needs a GPU, but none is visible")],
)
def test_cpu_host_raises_immediately_without_retry(monkeypatch, device, error, match):
    """Real CPU host (nvidia-smi absent): raise at once, never sleep/retry."""
    with _manager_on(monkeypatch, 0, nvidia_smi=False) as (dm, sleep), pytest.raises(error, match=match):
        dm.request_device("esmfold", "inst1", device=device, eviction_callback=_noop_callback)
    sleep.assert_not_called()  # no cold-start retry on a host with no nvidia-smi


def test_persistent_gpu_host_miss_raises_after_exhausting_retries(monkeypatch):
    """GPU host where GPUs never appear: retry the full budget, then raise."""
    with _manager_on(monkeypatch, 0, nvidia_smi=True) as (dm, sleep):
        with pytest.raises(RuntimeError, match="no GPUs visible"):
            dm.request_device("esmfold", "inst1", device="cuda", eviction_callback=_noop_callback)
        assert sleep.call_count == _GPU_DETECT_RETRIES


def test_lease_api_retries_transient_miss(monkeypatch):
    """The lease API (second raise site) also retries a transient cold-start miss."""
    with _manager_on(monkeypatch, _ready_after_one_miss()) as (dm, sleep):
        with dm.lease("esmfold", device="cuda") as device:
            assert device.startswith("cuda:")
    sleep.assert_called()  # retried rather than raising on the first 0


@pytest.mark.parametrize(
    ("setup", "device"),
    [
        (lambda mp, dm: mp.setenv("PROTO_HIDDEN_ACCELERATORS", "cuda"), "cuda"),
        (lambda mp, dm: mp.setenv("CUDA_VISIBLE_DEVICES", ""), "cuda"),
        (lambda mp, dm: dm.configure(managed_devices=["mps:0"]), "cuda"),
    ],
    ids=["hidden-kind", "cuda-visible-devices-empty", "managed-without-the-kind"],
)
def test_gpus_absent_by_configuration_refuse_without_retry(monkeypatch, setup, device):
    """GPUs hidden or excluded on purpose cannot appear on a re-poll, so the refusal comes at once."""
    with _manager_on(monkeypatch, 2, nvidia_smi=True) as (dm, sleep):
        install_fake_gpus(monkeypatch, 2, mps=1, nvidia_smi=True)
        setup(monkeypatch, dm)
        with pytest.raises((RuntimeError, ValueError)):
            dm.request_device("esmfold", "inst1", device=device, eviction_callback=_noop_callback)
    sleep.assert_not_called()
