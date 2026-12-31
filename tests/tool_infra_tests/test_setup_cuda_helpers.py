"""tests/tool_infra_tests/test_setup_cuda_helpers.py.

Tests for the CUDA and torch setup.sh helpers in standalone_helpers.sh, run in bash against a throwaway venv.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_HELPERS = (
    Path(__file__).resolve().parents[2]
    / "proto_tools"
    / "utils"
    / "standalone_helpers_source"
    / "standalone_helpers.sh"
)


@pytest.fixture
def venv(tmp_path: Path) -> Path:
    """A bare venv standing in for a tool env, with its bin/ first on PATH like setup.sh has it."""
    path = tmp_path / "env"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(path)], check=True)
    return path


def _fake_ptxas(venv: Path) -> Path:
    ptxas = venv / "cuda_env" / "bin" / "ptxas"
    ptxas.parent.mkdir(parents=True)
    ptxas.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 13.0'\n")
    ptxas.chmod(0o755)
    return ptxas


def _run_helper(venv: Path, command: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run ``command`` after sourcing the helpers, with ``venv`` as the tool env."""
    full_env = {**os.environ, "VENV_PATH": str(venv), "PATH": f"{venv / 'bin'}:{os.environ['PATH']}", **env}
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{_HELPERS}"; {command}'],
        capture_output=True,
        text=True,
        env=full_env,
        check=False,
    )


def _triton_ptxas_path_seen_by(venv: Path, **env: str) -> str:
    """What TRITON_PTXAS_PATH a fresh interpreter in ``venv`` starts with."""
    base = {k: v for k, v in os.environ.items() if k != "TRITON_PTXAS_PATH"}
    return subprocess.run(
        [str(venv / "bin" / "python"), "-c", "import os; print(os.environ.get('TRITON_PTXAS_PATH', ''))"],
        capture_output=True,
        text=True,
        env={**base, **env},
        check=True,
    ).stdout.strip()


def test_use_cuda_env_ptxas_leaves_a_callers_setting_alone(venv):
    """A TRITON_PTXAS_PATH the caller already set still wins."""
    _fake_ptxas(venv)
    assert _run_helper(venv, "proto_use_cuda_env_ptxas").returncode == 0

    assert _triton_ptxas_path_seen_by(venv, TRITON_PTXAS_PATH="/opt/cuda/bin/ptxas") == "/opt/cuda/bin/ptxas"


def test_use_cuda_env_ptxas_fails_setup_without_a_cuda_env_ptxas(venv):
    """With no runnable cuda_env ptxas, setup fails rather than pointing Triton at nothing."""
    result = _run_helper(venv, "proto_use_cuda_env_ptxas")

    assert result.returncode != 0
    assert _triton_ptxas_path_seen_by(venv) == ""


@pytest.mark.parametrize(
    ("floor", "spec", "expected"),
    [
        ("2.9.1", "torch==2.7.1", "torch==2.9.1"),
        ("2.9.1", "torch==2.6.*", "torch==2.9.1"),
        ("2.9.1", "torch==2.9.0", "torch==2.9.0"),
        ("2.9.1", "torch==2.11.0", "torch==2.11.0"),
        ("2.9.1", "torch>=2.5", "torch>=2.5"),
        ("", "torch==2.7.1", "torch==2.7.1"),  # no floor, as on every x86_64 index
    ],
)
def test_torch_spec_moves_only_a_pin_below_the_index_floor(venv, floor, spec, expected):
    """A pin older than the index's first torch takes the floor; anything the index can serve is kept."""
    result = _run_helper(venv, f'proto_torch_spec "{spec}"', RECOMMENDED_TORCH_FLOOR=floor)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_uv_override_file_holds_each_requirement_inside_the_env(venv):
    """The overrides file lives in the env, one requirement per line, ready for ``uv pip --override``."""
    result = _run_helper(venv, 'proto_uv_override_file "torch==2.9.1" \'torchaudio; sys_platform == "never"\'')

    assert result.returncode == 0, result.stderr
    path = Path(result.stdout.strip())
    assert path.parent == venv
    assert path.read_text() == 'torch==2.9.1\ntorchaudio; sys_platform == "never"\n'


def _fake_mamba(tmp_path: Path) -> Path:
    """A micromamba stand-in whose ``create -p <prefix>`` leaves a runnable ptxas in the prefix."""
    mamba = tmp_path / "micromamba"
    mamba.write_text(
        "#!/bin/bash\n"
        'while [ $# -gt 0 ]; do if [ "$1" = -p ]; then prefix="$2"; fi; shift; done\n'
        'mkdir -p "$prefix/bin"\n'
        "printf '#!/bin/sh\\necho release 13.0\\n' > \"$prefix/bin/ptxas\"\n"
        'chmod +x "$prefix/bin/ptxas"\n'
    )
    mamba.chmod(0o755)
    return mamba


@pytest.mark.parametrize(("index", "points_triton"), [("cu130", True), ("cu128", False)])
def test_cuda_toolkit_on_cu130_points_triton_at_its_ptxas(venv, tmp_path, index, points_triton):
    """Installing CUDA 13 for cu130 torch also hands Triton that ptxas; other indices keep Triton's own."""
    result = _run_helper(
        venv,
        "proto_install_cuda_toolkit",
        MAMBA_BIN=str(_fake_mamba(tmp_path)),
        RECOMMENDED_TORCH_INDEX=f"https://download.pytorch.org/whl/{index}",
        DETECTED_CUDA_VERSION="13",
    )

    assert result.returncode == 0, result.stderr
    expected = str(venv / "cuda_env" / "bin" / "ptxas") if points_triton else ""
    assert _triton_ptxas_path_seen_by(venv) == expected


def test_cuda_build_env_exposes_target_headers_and_repairs_libcudart(venv):
    """Torch's cpp_extension sees the target headers under CUDA_HOME/include, and a dangling libcudart.so is relinked."""
    cuda = venv / "cuda_env"
    (cuda / "targets" / "sbsa-linux" / "include").mkdir(parents=True)
    (cuda / "targets" / "sbsa-linux" / "include" / "cuda_runtime.h").write_text("")
    (cuda / "lib").mkdir()
    (cuda / "lib" / "libcudart.so.13.0.96").write_text("")
    (cuda / "lib" / "libcudart.so").symlink_to("libcudart.so.12.1.105")

    result = _run_helper(
        venv,
        'proto_cuda_build_env >/dev/null; echo "$CUDA_HOME|$CPATH|$LD_LIBRARY_PATH"',
        CPATH="",
        LD_LIBRARY_PATH="/sys/lib",
    )

    assert result.returncode == 0, result.stderr
    cuda_home, cpath, ld_path = result.stdout.strip().split("|")
    assert cuda_home == str(cuda)
    assert cpath == f"{cuda}/include:{cuda}/targets/sbsa-linux/include"
    assert ld_path == f"{cuda}/lib:/sys/lib"
    assert (cuda / "include" / "cuda_runtime.h").exists()
    assert os.readlink(cuda / "lib" / "libcudart.so") == "libcudart.so.13.0.96"


def test_cuda_build_env_fails_setup_without_a_cuda_env(venv):
    result = _run_helper(venv, "proto_cuda_build_env")

    assert result.returncode != 0
    assert "no CUDA target directory" in result.stderr


@pytest.mark.parametrize(("flag", "has_cudnn"), [((), True), (("--no-cudnn",), False)])
def test_cuda_toolkit_installs_cudnn_unless_opted_out(venv, tmp_path, flag, has_cudnn):
    """The toolkit includes cudnn by default; --no-cudnn drops it and never reaches micromamba as a package."""
    args_file = tmp_path / "mamba_args"
    mamba = tmp_path / "micromamba"
    mamba.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{args_file}"\n')
    mamba.chmod(0o755)

    result = _run_helper(
        venv,
        " ".join(["proto_install_cuda_toolkit", "12.1", *flag, '"gcc=12.*"']),
        MAMBA_BIN=str(mamba),
        RECOMMENDED_TORCH_INDEX="https://download.pytorch.org/whl/cu121",
    )

    assert result.returncode == 0, result.stderr
    packages = args_file.read_text().split()
    assert ("cudnn" in packages) is has_cudnn
    assert "--no-cudnn" not in packages
    assert "gcc=12.*" in packages
