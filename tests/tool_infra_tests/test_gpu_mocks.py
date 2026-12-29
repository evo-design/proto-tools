"""Tests of the fake GPU machine in ``tests/_gpu_mocks.py`` and the conftest guard behind it."""

from __future__ import annotations

from proto_tools.utils import device
from tests._gpu_mocks import fake_gpus
from tests.conftest import _restore_host_gpu_detection


def test_the_guard_restores_and_names_leaked_detection():
    original = device._cuda_inventory
    device._cuda_inventory = lambda: [(0, "GPU-leaked")]
    assert "proto_tools.utils.device._cuda_inventory" in _restore_host_gpu_detection()
    assert device._cuda_inventory is original


@fake_gpus(None)
def test_a_machine_with_no_inventory_reads_as_no_gpus():
    assert device._cuda_inventory() is None
    assert device.visible_gpus() == []
    assert not device.nvidia_smi_present()
