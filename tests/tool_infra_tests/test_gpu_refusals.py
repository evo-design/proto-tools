"""Tests for how ``uses_gpu`` reads its kind and the auto-skip on refusals for invisible GPU kinds, hardware and unverified platforms."""

import types

import pytest

from tests import conftest

_REASON = "backend 'reference' runs on cuda, and device='gpu' needs a GPU, but none is visible here"

_INNER_TESTS = f'''
import pytest

from proto_tools.backends import (
    BackendHardwareError,
    IncompatibleConfigSettingError,
    IncompatibleDeviceError,
    NoCompatibleBackendError,
    NoVisibleDeviceError,
)
from proto_tools.utils.platforms import UnverifiedPlatformWarning
from tests._gpu_mocks import install_fake_gpus


def _refusal():
    no_cuda = NoVisibleDeviceError("t", "reference", "{_REASON}", device="gpu", kinds=("cuda",))
    return NoCompatibleBackendError("t", {{"reference": no_cuda}})


@pytest.fixture
def refused_in_setup(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise _refusal()


@pytest.mark.uses_gpu
def test_invisible_kind(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise _refusal()


@pytest.mark.uses_gpu
def test_visible_kind(monkeypatch):
    install_fake_gpus(monkeypatch, 1)
    raise _refusal()


@pytest.mark.uses_gpu
def test_setup_refusal(refused_in_setup):
    pass


@pytest.mark.uses_gpu
def test_device_refusal(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise IncompatibleDeviceError("t", "reference", "backend 'reference' runs on cpu, not a GPU", device="gpu")


@pytest.mark.uses_gpu(kind=None)
def test_kind_none(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise _refusal()


@pytest.mark.uses_gpu(kind="cuda")
def test_kind_pinned(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise _refusal()


def test_unmarked(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise _refusal()


@pytest.mark.uses_env
def test_unverified_platform():
    raise UnverifiedPlatformWarning("mock is verified on linux-x86_64; this machine is darwin-arm64")


@pytest.mark.benchmark("mock-tool")
def test_unverified_platform_benchmark():
    raise UnverifiedPlatformWarning("mock is verified on linux-x86_64; this machine is darwin-arm64")


def test_unverified_platform_unmarked():
    raise UnverifiedPlatformWarning("mock is verified on linux-x86_64; this machine is darwin-arm64")


@pytest.mark.uses_env
def test_hardware_refusal():
    raise BackendHardwareError("t", "mock_metal", "it needs an Apple silicon Mac, and this is linux-x86_64")


@pytest.mark.uses_gpu(kind="cuda")
def test_hardware_refusal_kind_pinned():
    raise BackendHardwareError("t", "colabfold", "the NVIDIA driver is 535, and colabfold needs 560 or newer")


def test_hardware_refusal_unmarked():
    raise BackendHardwareError("t", "mock_metal", "it needs an Apple silicon Mac, and this is linux-x86_64")


@pytest.mark.uses_env
def test_setting_refusal():
    raise IncompatibleConfigSettingError("t", "mock_metal", "precision='fp64' is not implemented for backend 'mock_metal'")


def _mixed_refusal():
    old_macos = BackendHardwareError("t", "mock_metal", "it needs macOS 13, and this is macOS 12")
    return NoCompatibleBackendError("t", {{**_refusal().errors, "mock_metal": old_macos}})


@pytest.mark.uses_gpu
def test_mixed_refusal(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise _mixed_refusal()


@pytest.mark.uses_gpu(kind="cuda")
def test_mixed_refusal_kind_pinned(monkeypatch):
    install_fake_gpus(monkeypatch, 0)
    raise _mixed_refusal()


def _cpu_retry_refused(gpu_refusal):
    try:
        raise gpu_refusal
    except Exception as exc:
        raise IncompatibleDeviceError("t", "mock_metal", "backend 'mock_metal' runs on mps, not cpu", device="cpu") from exc


@pytest.mark.uses_gpu
def test_cpu_fallback_after_hardware_refusal():
    _cpu_retry_refused(BackendHardwareError("t", "mock_metal", "it needs macOS 13, and this is macOS 12"))


@pytest.mark.uses_gpu
def test_cpu_fallback_after_setting_refusal():
    _cpu_retry_refused(IncompatibleConfigSettingError("t", "mock_metal", "precision='fp64' is not implemented"))
'''


def test_skips_only_refusals_of_this_machine(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_inner=_INNER_TESTS)
    result = pytester.runpytest("-p", "tests._gpu_refusals", "-p", "no:randomly", "-v")
    result.assert_outcomes(skipped=9, failed=9)
    result.stdout.fnmatch_lines_random(
        [
            "*test_invisible_kind SKIPPED*",
            "*test_kind_none SKIPPED*",
            "*test_setup_refusal SKIPPED*",
            "*test_visible_kind FAILED*",
            "*test_device_refusal FAILED*",
            "*test_kind_pinned FAILED*",
            "*test_unmarked FAILED*",
            "*test_unverified_platform SKIPPED*",
            "*test_unverified_platform_benchmark SKIPPED*",
            "*test_unverified_platform_unmarked FAILED*",
            "*test_hardware_refusal SKIPPED*",
            "*test_hardware_refusal_kind_pinned SKIPPED*",
            "*test_hardware_refusal_unmarked FAILED*",
            "*test_setting_refusal FAILED*",
            "*test_mixed_refusal SKIPPED*",
            "*test_mixed_refusal_kind_pinned FAILED*",
            "*test_cpu_fallback_after_hardware_refusal SKIPPED*",
            "*test_cpu_fallback_after_setting_refusal FAILED*",
        ]
    )


@pytest.mark.parametrize("kwargs", [{}, {"kind": None}])
def test_kind_none_needs_a_gpu_of_any_kind(monkeypatch, kwargs) -> None:
    """``uses_gpu(kind=None)`` is the same as leaving ``kind`` out."""
    visible = {"cuda": 0, "mps": 1}
    monkeypatch.setattr(conftest, "_visible_gpus", lambda kind: (visible[kind], f"{visible[kind]} {kind}"))
    marker = pytest.mark.uses_gpu(1, **kwargs).mark
    item = types.SimpleNamespace(nodeid="t", iter_markers=lambda name: [marker])
    assert conftest._gpu_shortfall(item) is None
