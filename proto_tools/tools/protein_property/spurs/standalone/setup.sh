#!/bin/bash
# Setup script for the SPURS standalone environment.
#
# SPURS is installed from its Python 3.11 inference branch at a pinned commit. The published
# single-mutant checkpoint (Hugging Face cyclization9/SPURS, MIT, ungated) is downloaded into the
# toolkit's weights directory at a pinned revision and checked against its SHA-256. The ESM2-650M
# backbone it builds on is fetched by fair-esm into the toolkit's torch cache on first load.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up SPURS standalone environment..."

proto_install_pytorch

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

proto_resolve_weights_dir spurs

SPURS_HF_REVISION="0cc7a565af8f31eb122819f95a9d16e27b3d1596"
HF="https://huggingface.co/cyclization9/SPURS/resolve/${SPURS_HF_REVISION}"
mkdir -p "${WEIGHTS_DIR}/spurs/.hydra" "${WEIGHTS_DIR}/spurs/checkpoints"
proto_download_verified "${HF}/spurs/.hydra/config.yaml" "${WEIGHTS_DIR}/spurs/.hydra/config.yaml" \
    f19b40678b0b2af15a10b9281e1a7a52a6f68e40ff235771d71f5d81712e381c
proto_download_verified "${HF}/spurs/checkpoints/best.ckpt" "${WEIGHTS_DIR}/spurs/checkpoints/best.ckpt" \
    9a1fd0e0b123dc74cc394591034288348594aa9b2f4d152ad808a24d4cd5c642

echo "SPURS setup complete!"
