#!/bin/bash
# Setup script for ProGen3 standalone environment
set -euo pipefail
source standalone_helpers.sh

# Upstream's torch 2.5 and flash-attn pins have no aarch64 CUDA wheels, so aarch64 uses torch 2.9.1 on
# cu129 (megablocks fails to build on CUDA 13) and compiles flash-attn.
PROGEN3_CUDA_TOOLKIT="12.4.*"
PROGEN3_TORCH_SPEC="torch>=2.5.0,<2.5.2"
PROGEN3_TORCH_INDEX="https://download.pytorch.org/whl/cu124"
FLASH_ATTN_VERSION="2.7.4.post1"
OVERRIDE_ARGS=()
PROGEN3_MAX_JOBS=4
if [ "$(uname -m)" = "aarch64" ]; then
    # Parallel flash-attn compile like flash-attn's own default: min(cores/2, free GB/9)
    _avail_gb=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    PROGEN3_MAX_JOBS=$(( $(nproc) / 2 < _avail_gb / 9 ? $(nproc) / 2 : _avail_gb / 9 ))
    [ "$PROGEN3_MAX_JOBS" -ge 1 ] || PROGEN3_MAX_JOBS=1
    PROGEN3_CUDA_TOOLKIT="12.9.*"
    PROGEN3_TORCH_SPEC="torch==2.9.1"
    PROGEN3_TORCH_INDEX="https://download.pytorch.org/whl/cu129"
    FLASH_ATTN_VERSION="2.8.3.post2"
    # megablocks pins torch<2.5.2; keep the torch installed above
    OVERRIDE_ARGS=(--override "$(proto_uv_override_file "$PROGEN3_TORCH_SPEC")")
fi

echo "Setting up ProGen3 standalone environment..."

echo "Clearing package caches for ABI-sensitive dependencies..."
uv cache clean torch 2>/dev/null || true
uv cache clean flash-attn 2>/dev/null || true
uv cache clean megablocks 2>/dev/null || true

# ============================================================================
# Install CUDA toolkit + compatible GCC via micromamba
# ============================================================================
# Pin CUDA 12.4 to match cu124 torch wheels. cuda-version pin (via conda-forge)
# forces sub-packages to align, preventing nvJitLink symbol errors from mismatched
# system CUDA on LD_LIBRARY_PATH.
proto_install_cuda_toolkit "$PROGEN3_CUDA_TOOLKIT" cuda-nvcc cuda-nvtx "gcc=13.*" "gxx=13.*"
if [ "$(uname -m)" = "aarch64" ]; then
    # Triton's bundled ptxas can reject newer GPU architectures; use the env's CUDA 12.9 ptxas
    proto_use_cuda_env_ptxas
fi

proto_cuda_build_env

# nvtx3 headers may be installed under nsight-compute; symlink to standard include path
if [ ! -e "$CUDA_HOME/include/nvtx3" ]; then
    NVTX_SRC=$(find "$CUDA_HOME" -path "*/nvtx/include/nvtx3" -type d 2>/dev/null | head -1)
    if [ -n "$NVTX_SRC" ]; then
        ln -s "$NVTX_SRC" "$CUDA_HOME/include/nvtx3"
        echo "Symlinked nvtx3 headers from $NVTX_SRC"
    fi
fi

# ============================================================================
# Install Python packages
# ============================================================================
echo "Installing torch..."
# Pin torch to upstream progen3's requirement (torch>=2.5.0,<2.5.2).
# flash-attn and megablocks wheels must match this exact torch ABI.
# Upstream uses cu124 wheels; torch 2.5.x is not on the cu126 index.
# torch 2.5.x pins nvidia-cudnn-cu12==9.1.0.70, which the cu124 index no longer carries; without
# this uv's first-index default refuses to source it from PyPI, where it remains.
uv pip install "$PROGEN3_TORCH_SPEC" --extra-index-url "$PROGEN3_TORCH_INDEX" --index-strategy unsafe-best-match --refresh

echo "Installing build dependencies..."
uv pip install psutil ninja packaging setuptools wheel numpy

echo "Installing flash-attn..."
# Matches upstream progen3 setup.sh: flash-attn==2.7.4.post1
MAX_JOBS="${MAX_JOBS:-$PROGEN3_MAX_JOBS}" uv pip install --no-build-isolation "flash-attn==${FLASH_ATTN_VERSION}" --refresh ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}

# Check flash-attn's extension loads. It links torch's libraries, so import torch first.
if ! python -c "import torch, flash_attn_2_cuda" 2>/dev/null; then
    echo "flash-attn wheel has ABI mismatch, rebuilding from source..."
    MAX_JOBS="${MAX_JOBS:-$PROGEN3_MAX_JOBS}" uv pip install --no-build-isolation --no-binary flash-attn --reinstall-package flash-attn "flash-attn==${FLASH_ATTN_VERSION}" ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}
fi

echo "Installing megablocks..."
# Matches upstream progen3 setup.sh: megablocks[gg]==0.7.0
uv pip install --no-build-isolation "megablocks[gg]==0.7.0" --refresh ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}

echo "Installing progen3..."
uv pip install "progen3 @ git+https://github.com/Profluent-AI/progen3.git@5c8c88c10b369a8c3044e11d586266f68dfca0bf" ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}

# Validate progen3 import
if ! python -c "from progen3.modeling import ProGen3ForCausalLM; print('ProGen3 import OK')"; then
    echo "ERROR: progen3 setup: import 'from progen3.modeling import ProGen3ForCausalLM' failed after install" >&2
    exit 1
fi

# ============================================================================
# Generate sitecustomize.py to preload CUDA libs at Python startup
# ============================================================================
SITE_PACKAGES=$($PYTHON_EXE -c "import site; print(site.getsitepackages()[0])")
cat > "$SITE_PACKAGES/sitecustomize.py" <<'SITECUSTOMIZE'
# Auto-generated CUDA environment setup for ProGen3 venv
import os
import glob
import site
import ctypes

sp = site.getsitepackages()[0]
venv_root = os.path.normpath(os.path.join(sp, "..", "..", ".."))
cuda_home = os.path.join(venv_root, "cuda_env")

os.environ["CUDA_HOME"] = cuda_home
os.environ["PATH"] = f"{venv_root}/bin:{cuda_home}/bin:" + os.environ.get("PATH", "")

# Pre-load CUDA libs from cuda_env so flash-attn/megablocks use matching versions.
_cuda_lib = os.path.join(cuda_home, "lib")
for pattern in ["libcudnn*.so.*", "libcublas.so.*", "libcublasLt.so.*",
                "libcusparse*.so.*", "libnvrtc*.so.*"]:
    for lib_path in sorted(glob.glob(os.path.join(_cuda_lib, pattern)), reverse=True):
        basename = os.path.basename(lib_path)
        so_idx = basename.find(".so.")
        if so_idx >= 0:
            ver_part = basename[so_idx + 4:]
            if ver_part.count(".") >= 1:
                try:
                    ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
SITECUSTOMIZE

echo "ProGen3 setup complete!"
