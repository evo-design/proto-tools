"""tests/tool_infra_tests/test_compute_deps.py.

Tests for centralized compute dependency detection.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

import proto_tools
from proto_tools.utils import system_info
from proto_tools.utils.compute_deps import detect_compute_environment
from proto_tools.utils.persistent_worker import _build_subprocess_env, _parse_env_vars_file
from proto_tools.utils.system_info import GPUDevice, GPUInfo, get_gpu_info
from tests._gpu_mocks import install_fake_gpus

_AARCH64_GPU_INFO = GPUInfo(
    available=True,
    count=1,
    driver_version="580.95.05",
    cuda_version="13.0",
    devices=[GPUDevice(index=0, name="GPU", compute_capability="12.1", vram_gb=16.0)],
)


@pytest.mark.parametrize(("machine", "flash_attn_archs"), [("aarch64", "120"), ("x86_64", None)])
def test_flash_attn_builds_target_the_detected_gpu_family_on_aarch64(machine, flash_attn_archs):
    """linux-aarch64 builds flash-attn from source, so it compiles only the GPU's arch family; x86_64 installs wheels."""
    with (
        patch("proto_tools.utils.system_info.get_gpu_info", return_value=_AARCH64_GPU_INFO),
        patch("proto_tools.utils.compute_deps.platform.machine", return_value=machine),
    ):
        env = detect_compute_environment()
    assert env.get("FLASH_ATTN_CUDA_ARCHS") == flash_attn_archs


@pytest.mark.parametrize("toolkit", ["evo1", "progen3"])
@pytest.mark.parametrize(("user_value", "archs"), [(None, "120"), ("80;90", "80;90")])
def test_a_users_flash_attn_archs_reach_the_source_builds(monkeypatch, toolkit, user_value, archs):
    """The toolkits that compile flash-attn on linux-aarch64 get the user's own archs, else this GPU's."""
    if user_value is None:
        monkeypatch.delenv("FLASH_ATTN_CUDA_ARCHS", raising=False)
    else:
        monkeypatch.setenv("FLASH_ATTN_CUDA_ARCHS", user_value)
    env_vars = _parse_env_vars_file(
        Path(proto_tools.__file__).parent / "tools" / "causal_models" / toolkit / "standalone" / "env_vars.txt"
    )
    with (
        patch("proto_tools.utils.system_info.get_gpu_info", return_value=_AARCH64_GPU_INFO),
        patch("proto_tools.utils.compute_deps.platform.machine", return_value="aarch64"),
    ):
        env = _build_subprocess_env("cpu", tool_env_vars=env_vars, toolkit=toolkit)
    assert env.get("FLASH_ATTN_CUDA_ARCHS") == archs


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
