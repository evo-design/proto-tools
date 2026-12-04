#!/bin/bash
# Setup script for the DeepSTABp standalone environment.
#
# ProtT5-XL-UniRef50 is fetched by transformers into the toolkit's Hugging Face cache on first
# load. The DeepSTABp regressor checkpoint ships in the upstream GitHub repository and is
# downloaded here, pinned to a commit and checked against its SHA-256.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up DeepSTABp standalone environment..."

proto_install_pytorch

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

proto_resolve_weights_dir deepstabp

DEEPSTABP_COMMIT="87acc74a2d88745fcbedf75335922e2a02b68de1"
CKPT_URL="https://raw.githubusercontent.com/CSBiology/deepStabP/${DEEPSTABP_COMMIT}/src/Api/trained_model/b25_sampled_10k_tuned_2_d01/checkpoints/epoch%3D1-step%3D2316.ckpt"
proto_download_verified "$CKPT_URL" "${WEIGHTS_DIR}/deepstabp_b25_sampled_10k_tuned_2_d01.ckpt" \
    75b354e2ec9745920c5a7d8f88ba9c53d1d48b614b155d51daaeb7b0b853ceed

echo "DeepSTABp setup complete!"
