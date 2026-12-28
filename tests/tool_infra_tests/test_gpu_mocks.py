"""Tests of the fake GPU machine in ``tests/_gpu_mocks.py`` and the conftest guard behind it."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from proto_tools.utils import device
from tests._gpu_mocks import fake_gpus, install_fake_gpus
from tests.conftest import _restore_host_gpu_detection

_HOST = "2,3"


@fake_gpus(3)
def test_the_marker_installs_the_machine():
    assert [str(gpu) for gpu in device.visible_gpus()] == ["cuda:0", "cuda:1", "cuda:2"]
    assert device.nvidia_smi_present()
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


@fake_gpus(4, cuda_visible_devices="2,1", exclusive=True)
def test_the_marker_takes_the_installers_keywords():
    assert device.cuda_physical_indices() == [2, 1]
    assert device.is_exclusive_process_mode()


@fake_gpus(2)
def test_an_installed_machine_replaces_the_marked_one(monkeypatch):
    install_fake_gpus(monkeypatch, 0, nvidia_smi=False)
    assert device.visible_gpus() == []
    assert not device.nvidia_smi_present()


@pytest.mark.parametrize("interrupt", [None, RuntimeError, KeyboardInterrupt], ids=["clean", "error", "ctrl-c"])
def test_a_test_edit_on_top_of_the_fake_unwinds_to_the_host(interrupt):
    """A test's own edits unwind with the fake, in reverse order, even when the test is interrupted."""
    original = device._cuda_inventory
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": _HOST}):
        monkeypatch = pytest.MonkeyPatch()
        try:
            install_fake_gpus(monkeypatch, 8)
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")
            monkeypatch.setattr(device, "_cuda_inventory", lambda: [(0, "GPU-other")])
            if interrupt is not None:
                raise interrupt("interrupted")
        except BaseException as error:
            assert interrupt is not None and isinstance(error, interrupt)
        finally:
            monkeypatch.undo()
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == _HOST
    assert device._cuda_inventory is original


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
