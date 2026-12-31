#!/bin/bash
# Setup script for Borzoi standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Borzoi standalone environment..."

echo "Installing PyTorch and borzoi-pytorch..."
# torch==2.7.1, or the index's first torch where it serves none that old (cu130).
BORZOI_TORCH_SPEC=$(proto_torch_spec "torch==2.7.1")
uv pip install "$BORZOI_TORCH_SPEC" borzoi-pytorch==0.5.1 --extra-index-url "${RECOMMENDED_TORCH_INDEX}"

ARCH=$(uname -m)
if [ "$ARCH" = "aarch64" ]; then
    echo "WARNING: Skipping flash-attn installation — pre-built wheel is x86_64 only."
    echo "Borzoi may not work correctly without flash-attn on this platform."
else
    echo "Installing flash-attn from pre-built wheel..."
    pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
fi

echo "Borzoi setup complete!"
