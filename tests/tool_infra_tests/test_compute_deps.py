"""tests/tool_infra_tests/test_compute_deps.py.

Tests for centralized compute dependency detection.
"""

from unittest.mock import patch

import pytest

from proto_tools.utils import system_info
from proto_tools.utils.compute_deps import (
    _get_jax_spec,
    _get_torch_index,
    _get_torch_spec,
    detect_compute_environment,
)
from proto_tools.utils.system_info import GPUDevice, GPUInfo, get_gpu_info
from tests._gpu_mocks import install_fake_gpus

# ── Compatibility matrix lookup ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "driver,expected_spec,expected_variant",
    [
        (400, "torch>=2.1,<2.4", "cu118"),
        (525, "torch>=2.4,<3", "cu126"),
        (549, "torch>=2.4,<3", "cu126"),
        (550, "torch>=2.5,<3", "cu126"),
        (569, "torch>=2.5,<3", "cu126"),
        (570, "torch>=2.8,<3", "cu128"),
        (999, "torch>=2.8,<3", "cu128"),
    ],
)
def test_torch_spec_and_index_pick_the_highest_bucket_at_or_below_driver(driver, expected_spec, expected_variant):
    """Each driver maps to the newest compatibility bucket it satisfies, including bucket boundaries."""
    assert _get_torch_spec(driver) == expected_spec
    assert _get_torch_index(driver) == f"https://download.pytorch.org/whl/{expected_variant}"


def test_cuda13_requires_driver_580():
    """JAX cuda13 variant should only be used with driver >= 580."""
    # Driver 570 with CUDA 13 should fall back to cuda12
    spec, variant = _get_jax_spec(570, 13)
    assert variant == "cuda12"
    assert "cuda12" in spec

    # Driver 580+ with CUDA 13 should use cuda13
    spec, variant = _get_jax_spec(580, 13)
    assert variant == "cuda13"
    assert "cuda13" in spec


# ── detect_compute_environment ───────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _clear_caches():
    """Clear LRU caches before each test to ensure mocks work correctly."""
    get_gpu_info.cache_clear()
    detect_compute_environment.cache_clear()
    yield
    get_gpu_info.cache_clear()
    detect_compute_environment.cache_clear()


def test_cpu_only():
    """CPU-only systems should get CPU recommendations."""
    fake_gpu_info = GPUInfo(
        available=False,
        count=0,
        driver_version=None,
        cuda_version=None,
        devices=[],
    )

    with patch(
        "proto_tools.utils.system_info.get_gpu_info",
        return_value=fake_gpu_info,
    ):
        env = detect_compute_environment()

    assert env["DETECTED_COMPUTE_PLATFORM"] == "cpu"
    assert env["RECOMMENDED_TORCH_SPEC"] == "torch"
    assert env["RECOMMENDED_TORCH_INDEX"] == "https://download.pytorch.org/whl/cpu"
    assert env["RECOMMENDED_JAX_SPEC"] == "jax"
    assert "DETECTED_DRIVER_VERSION" not in env
    assert "DETECTED_CUDA_VERSION" not in env
    assert "RECOMMENDED_JAX_VARIANT" not in env


def test_malformed_driver_version():
    """Malformed driver version should use fallback range."""
    fake_gpu_info = GPUInfo(
        available=True,
        count=1,
        driver_version="unknown",
        cuda_version="12.4",
        devices=[
            GPUDevice(
                index=0,
                name="NVIDIA GPU",
                compute_capability="8.0",
                vram_gb=16.0,
            )
        ],
    )

    with patch(
        "proto_tools.utils.system_info.get_gpu_info",
        return_value=fake_gpu_info,
    ):
        env = detect_compute_environment()

    assert env["RECOMMENDED_TORCH_SPEC"] == "torch>=2.1,<2.4"
    assert env["RECOMMENDED_JAX_SPEC"] == "jax[cuda12]>=0.4.20,<1"


def test_malformed_cuda_version():
    """Malformed CUDA version should default to CUDA 12."""
    fake_gpu_info = GPUInfo(
        available=True,
        count=1,
        driver_version="550.127",
        cuda_version="unknown",
        devices=[
            GPUDevice(
                index=0,
                name="NVIDIA GPU",
                compute_capability="8.0",
                vram_gb=16.0,
            )
        ],
    )

    with patch(
        "proto_tools.utils.system_info.get_gpu_info",
        return_value=fake_gpu_info,
    ):
        env = detect_compute_environment()

    assert env["DETECTED_CUDA_VERSION"] == "12"
    assert "cuda12" in env["RECOMMENDED_JAX_SPEC"]
    assert env["RECOMMENDED_JAX_VARIANT"] == "cuda12"


def test_missing_driver_version():
    """Missing driver version (None) should use fallback range."""
    fake_gpu_info = GPUInfo(
        available=True,
        count=1,
        driver_version=None,
        cuda_version="12.4",
        devices=[
            GPUDevice(
                index=0,
                name="NVIDIA GPU",
                compute_capability="8.0",
                vram_gb=16.0,
            )
        ],
    )

    with patch(
        "proto_tools.utils.system_info.get_gpu_info",
        return_value=fake_gpu_info,
    ):
        env = detect_compute_environment()

    assert env["RECOMMENDED_TORCH_SPEC"] == "torch>=2.1,<2.4"


def test_missing_cuda_version():
    """Missing CUDA version (None) should default to CUDA 12."""
    fake_gpu_info = GPUInfo(
        available=True,
        count=1,
        driver_version="550.127",
        cuda_version=None,
        devices=[
            GPUDevice(
                index=0,
                name="NVIDIA GPU",
                compute_capability="8.0",
                vram_gb=16.0,
            )
        ],
    )

    with patch(
        "proto_tools.utils.system_info.get_gpu_info",
        return_value=fake_gpu_info,
    ):
        env = detect_compute_environment()

    assert env["DETECTED_CUDA_VERSION"] == "12"
    assert "cuda12" in env["RECOMMENDED_JAX_SPEC"]


@pytest.mark.parametrize(("version_file", "torch_variant"), [("535.261.03\n", "cu126"), (None, "cu118")])
def test_gpus_without_nvidia_smi_still_get_a_cuda_build(monkeypatch, tmp_path, version_file, torch_variant):
    """GPUs the CUDA driver lists without nvidia-smi get a CUDA build, using the kernel module's driver version."""
    install_fake_gpus(monkeypatch, 1, nvidia_smi=False)
    path = tmp_path / "version"
    if version_file is not None:
        path.write_text(version_file)
    monkeypatch.setattr(system_info, "_NVIDIA_DRIVER_VERSION_FILES", (path,))
    env = detect_compute_environment()
    assert env["DETECTED_COMPUTE_PLATFORM"] == "cuda"
    assert env["RECOMMENDED_TORCH_INDEX"] == f"https://download.pytorch.org/whl/{torch_variant}"
