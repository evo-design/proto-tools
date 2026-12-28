"""tests/tool_infra_tests/test_colabfold_backend.py.

Tests for the ``colabfold`` backend's machine checks: the release variant a GPU takes, and why a
machine cannot run the backend (no GPU, an old card, a driver below its variant's floor, an old macOS).
"""

from __future__ import annotations

import functools

import pytest

import proto_tools.backends.colabfold as colabfold
from proto_tools.backends.colabfold import colabfold_hardware_reason
from proto_tools.utils.system_info import GPUDevice, GPUInfo


def _fake_gpu_info(monkeypatch, info: GPUInfo) -> None:
    """Make nvidia-smi report ``info``; cached like the real one, whose cache teardown clears."""
    monkeypatch.setattr("proto_tools.utils.system_info.get_gpu_info", functools.cache(lambda: info))


def _machine(monkeypatch, platform_name: str, *, capability: str = "9.0", driver: str = "560.35") -> None:
    """Fake a Linux machine with one NVIDIA GPU of ``capability`` on ``driver``."""
    card = GPUDevice(index=0, name="Fake GPU", compute_capability=capability, vram_gb=80.0)
    info = GPUInfo(available=True, count=1, driver_version=driver, cuda_version="12.6", devices=[card])
    monkeypatch.setattr(colabfold, "platform_key", lambda: platform_name)
    _fake_gpu_info(monkeypatch, info)
    monkeypatch.setattr("proto_tools.utils.device.cuda_physical_indices", lambda: [0])


@pytest.mark.parametrize(
    ("platform_name", "capability", "driver", "reason"),
    [
        ("linux-x86_64", "9.0", "560.35", None),
        ("linux-x86_64", "7.0", "560.35", "compute capability 7.0, and the linux-x86_64 builds need 7.5"),
        ("linux-aarch64", "7.5", "580.1", "compute capability 7.5, and the linux-aarch64 builds need 8.0"),
        ("linux-x86_64", "9.0", "520.1", "cu126 build for Fake GPU needs NVIDIA driver 525"),
        ("linux-x86_64", "12.0", "560.35", "cu128 build for Fake GPU needs NVIDIA driver 570"),
        ("linux-aarch64", "12.1", "580.1", None),
    ],
)
def test_cuda_reason(monkeypatch, platform_name, capability, driver, reason):
    _machine(monkeypatch, platform_name, capability=capability, driver=driver)
    found = colabfold_hardware_reason("cuda:0")
    assert found == reason if reason is None else reason in found


def test_cuda_reason_without_a_gpu(monkeypatch):
    _machine(monkeypatch, "linux-x86_64")
    _fake_gpu_info(monkeypatch, GPUInfo(available=False, count=0, driver_version=None, cuda_version=None))
    assert "nvidia-smi reports none" in colabfold_hardware_reason("cuda:0")


def test_a_device_past_the_visible_gpus_is_refused(monkeypatch):
    _machine(monkeypatch, "linux-x86_64")
    assert "names no GPU" in colabfold_hardware_reason("cuda:1")


@pytest.mark.parametrize(("release", "refused"), [("15.2", False), ("13.0", False), ("12.7", True)])
def test_mps_reason(monkeypatch, release, refused):
    monkeypatch.setattr(colabfold, "platform_key", lambda: "darwin-arm64")
    monkeypatch.setattr(colabfold.platform, "mac_ver", lambda: (release, ("", "", ""), "arm64"))
    assert (colabfold_hardware_reason("mps:0") is not None) == refused


@pytest.mark.parametrize(
    ("platform_name", "device", "reason"),
    [
        ("darwin-arm64", "cuda:0", "on a Mac it runs on mps"),
        ("linux-x86_64", "mps:0", "on Linux it runs on cuda"),
        ("windows-x86_64", "cuda:0", "it ships builds for"),
    ],
)
def test_wrong_kind_or_platform(monkeypatch, platform_name, device, reason):
    monkeypatch.setattr(colabfold, "platform_key", lambda: platform_name)
    assert reason in colabfold_hardware_reason(device)
