"""Device utility tests that read this host's real GPUs."""

import pytest

from proto_tools.utils import device

_REAL_CUDA_INVENTORY = device._cuda_inventory


@pytest.mark.uses_gpu(kind="cuda")
def test_libcuda_inventory_matches_nvidia_smi(monkeypatch):
    if device._run_nvidia_smi_query("--query-gpu=index,uuid", "--format=csv,noheader") is None:
        pytest.skip("nvidia-smi is not installed")
    monkeypatch.setattr(device, "_LIBCUDA_INVENTORY", {})
    assert device._libcuda_inventory() == _REAL_CUDA_INVENTORY()
