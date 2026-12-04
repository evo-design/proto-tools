#!/bin/bash
# Setup script for the Nucleo standalone environment.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Nucleo standalone environment..."

# Nucleo v1.0.1 (code tag and Hugging Face weights revision).
NUCLEO_COMMIT=498cbd872d1d183907c1c6bf610cb3c3e386e2a9
NUCLEO_HF=https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/resolve/v1.0.1
# sha256 from release_data/checkpoints/SHA256SUMS of that commit.
POST_CASP_SHA256=88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51
KERNEL_SHA256=8fce443f5b1cd051f49f41d4978ca26b4e377e33851f89769e0fc653027472c7
# Chemical component dictionary as Protenix distributes it (docs/install.md, section 4); no published
# checksum, so these are the sha256 of the files fetched on 2026-12-04.
CCD_URL=https://af3-dev.tos-cn-beijing.volces.com/release_data
CCD_CIF_SHA256=7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0
CCD_PKL_SHA256=2d6caced2d26c62015115a1d0a50f4106755a300e0c2a2d2b5c101c9038dcbcd

# cuEquivariance ops wheels are Linux x86_64 only.
if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
    echo "ERROR: nucleo setup: Nucleo requires Linux x86_64 (detected $(uname -s) $(uname -m))" >&2
    exit 1
fi

# GPU stack per upstream env file: environment.yml for compute capability below 10 (A100, H100, H200, L4),
# environment-bw.yml for Blackwell (10 and above). TORCH_CUDA_ARCH_LIST comes from compute_deps.py.
GPU_ARCH_MAJOR="${TORCH_CUDA_ARCH_LIST:-0}"
GPU_ARCH_MAJOR="${GPU_ARCH_MAJOR%%.*}"
if [ "$GPU_ARCH_MAJOR" -ge 10 ] 2>/dev/null; then
    echo "Blackwell GPU (arch ${TORCH_CUDA_ARCH_LIST}): environment-bw.yml stack (torch 2.11, CUDA 13.0)"
    TORCH_INDEX=https://download.pytorch.org/whl/cu130
    GPU_PACKAGES=("torch==2.11.0" "triton==3.6.0" "cuequivariance==0.13.0" "cuequivariance-torch==0.13.0"
        "cuequivariance-ops-cu13==0.13.0" "cuequivariance-ops-torch-cu13==0.13.0")
    PREBUILT_KERNEL=0
else
    echo "environment.yml stack (torch 2.7.1, CUDA 12.8)"
    TORCH_INDEX=https://download.pytorch.org/whl/cu128
    GPU_PACKAGES=("torch==2.7.1" "triton==3.3.1" "cuequivariance==0.9.1" "cuequivariance-torch==0.9.1"
        "cuequivariance-ops-cu12==0.9.1" "cuequivariance-ops-torch-cu12==0.9.1")
    PREBUILT_KERNEL=1
fi
uv pip install "${GPU_PACKAGES[@]}" -r requirements.txt \
    --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match

# The runners read configs and data relative to the checkout, so upstream installs it editable only.
NUCLEO_SRC="$VENV_PATH/nucleo_src"
proto_download_archive "https://codeload.github.com/RNA-Structure-AI-HHMI/nucleo/tar.gz/${NUCLEO_COMMIT}" \
    "$NUCLEO_SRC" -z --strip-components=1
uv pip install --no-deps -e "$NUCLEO_SRC"

proto_resolve_weights_dir nucleo
proto_download_verified "$NUCLEO_HF/nucleo_post_casp.pt" "$WEIGHTS_DIR/nucleo_post_casp.pt" "$POST_CASP_SHA256"
proto_download_verified "$CCD_URL/components.v20240608.cif" \
    "$WEIGHTS_DIR/ccd_cache/components.v20240608.cif" "$CCD_CIF_SHA256"
proto_download_verified "$CCD_URL/components.v20240608.cif.rdkit_mol.pkl" \
    "$WEIGHTS_DIR/ccd_cache/components.v20240608.cif.rdkit_mol.pkl" "$CCD_PKL_SHA256"
# configs/configs_data.py falls back to release_data/ccd_cache of the checkout.
ln -sfn "$WEIGHTS_DIR/ccd_cache" "$NUCLEO_SRC/release_data/ccd_cache"

if [ "$PREBUILT_KERNEL" = 1 ]; then
    # The release's fused layer-norm build (torch 2.7.1, CUDA 12.8; sm_80, sm_90), placed beside layer_norm.py
    # as scripts/fetch_weights.sh does. Without it the kernel is built on first use or torch's layer norm runs.
    KERNEL=kernels/torch2.7.1_cu128/fast_layer_norm_cuda_v2.so
    proto_download_verified "$NUCLEO_HF/$KERNEL" "$WEIGHTS_DIR/$KERNEL" "$KERNEL_SHA256"
    cp -f "$WEIGHTS_DIR/$KERNEL" "$NUCLEO_SRC/nucleo/model/layer_norm/fast_layer_norm_cuda_v2.so"
fi

python -c "import runner.predict_rna, nucleo.model.nucleo; print('Nucleo imports OK')"
echo "Nucleo setup complete!"
