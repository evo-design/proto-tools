"""Tests for how ``uses_gpu`` reads its kind and the auto-skip on refusals for invisible GPU kinds and unverified platforms."""

import types

import pytest

from tests import conftest

_REASON = "backend 'reference' runs on cuda, and device='gpu' needs a GPU, but none is visible here"

_INNER_TESTS = f'''
import pytest

from proto_tools.backends import IncompatibleDeviceError, NoCompatibleBackendError, NoVisibleDeviceError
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


def test_unverified_platform_unmarked():
    raise UnverifiedPlatformWarning("mock is verified on linux-x86_64; this machine is darwin-arm64")
'''


def test_skips_only_refusals_of_this_machine(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_inner=_INNER_TESTS)
    result = pytester.runpytest("-p", "tests._gpu_refusals", "-p", "no:randomly", "-v")
    result.assert_outcomes(skipped=4, failed=5)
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
            "*test_unverified_platform_unmarked FAILED*",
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
