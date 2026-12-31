#!/bin/bash
# Setup script for Evo1 standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Evo1 standalone environment..."

echo "Clearing package caches for ABI-sensitive dependencies..."
uv cache clean torch 2>/dev/null || true
uv cache clean flash-attn 2>/dev/null || true

# ============================================================================
# Install CUDA toolkit via micromamba (needed for flash-attn source builds)
# ============================================================================
# Determine CUDA toolkit version to install.
# DETECTED_CUDA_VERSION is injected by compute_deps.py (e.g., "12" or "13").
# Cap at 12.8 for CUDA 13+ since toolkit 13 is too new for PyTorch JIT.
DETECTED_CUDA_MAJOR="${DETECTED_CUDA_VERSION:-12}"
if [ "$DETECTED_CUDA_MAJOR" -ge 13 ] 2>/dev/null; then
    CUDA_TOOLKIT_VERSION="12.8"
    echo "Detected CUDA ${DETECTED_CUDA_MAJOR} — using CUDA toolkit ${CUDA_TOOLKIT_VERSION} for compatibility"
else
    CUDA_TOOLKIT_VERSION="${DETECTED_CUDA_MAJOR}.1"
    echo "Detected CUDA ${DETECTED_CUDA_MAJOR} — using CUDA toolkit ${CUDA_TOOLKIT_VERSION}"
fi

# flash-attn wheels need the exact torch they were built for (2.7.1). On an index without 2.7 (cu130),
# use its first torch.
EVO1_TORCH_SPEC=$(proto_torch_spec "torch==2.7.1")
FLASH_ATTN_VERSION="2.8.0.post2"
# On cu130 flash-attn builds from source, which needs CUDA 13 and a release that builds with it.
if [[ "${RECOMMENDED_TORCH_INDEX:-}" == */cu130 ]]; then
    CUDA_TOOLKIT_VERSION="13.0"
    FLASH_ATTN_VERSION="2.8.3.post2"
fi

# torch's wheels bring their own cudnn
proto_install_cuda_toolkit "$CUDA_TOOLKIT_VERSION" --no-cudnn "cuda-nvcc=${CUDA_TOOLKIT_VERSION}" "gcc=12.*" "gxx=12.*" "sysroot_linux-64=2.17"
proto_cuda_build_env

# ============================================================================
# Install Python packages
# ============================================================================
echo "Installing torch..."
uv pip install "${EVO1_TORCH_SPEC}" --extra-index-url "${RECOMMENDED_TORCH_INDEX}" --refresh

# flash-attn's build (--no-build-isolation, below) imports psutil and packaging from this env without
# declaring them. ninja makes a source build compile in parallel.
uv pip install psutil packaging ninja

echo "Installing dependencies from requirements.txt..."
# Build flash-attn against the installed torch, and pin it, or evo-model pulls the newest.
uv pip install -r requirements.txt "flash-attn==${FLASH_ATTN_VERSION}" --extra-index-url "${RECOMMENDED_TORCH_INDEX}" --no-build-isolation-package flash-attn --refresh

# Check flash-attn's extension loads. It links torch's libraries, so import torch first.
if ! python -c "import torch, flash_attn_2_cuda" 2>/dev/null; then
    echo "WARNING: flash-attn wheel has ABI mismatch (flash_attn_2_cuda import failed)"
    echo "Rebuilding from source... This can take 30+ minutes."
    uv pip install --no-build-isolation --no-binary flash-attn --reinstall-package flash-attn "flash-attn==${FLASH_ATTN_VERSION}"
fi

echo "If installation fails, follow upstream setup guide:"
echo "  - https://github.com/evo-design/evo"

echo "Evo1 setup complete!"
