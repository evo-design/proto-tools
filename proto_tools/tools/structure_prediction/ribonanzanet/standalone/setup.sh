#!/bin/bash
# Setup script for RibonanzaNet standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up RibonanzaNet standalone environment..."

proto_install_pytorch

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

# ============================================================================
# Model code (Shujun-He/RibonanzaNet, MIT) and the public 2A3/DMS checkpoint
# (DasLab/rnet-inference, MIT), each pinned to a commit and a SHA-256.
# ============================================================================
proto_resolve_weights_dir ribonanzanet

NETWORK_COMMIT="efebd44e79615fb23f685971875e8903b04cbdce"
NETWORK_BASE="https://raw.githubusercontent.com/Shujun-He/RibonanzaNet/${NETWORK_COMMIT}"
declare -A CODE_SHA256=(
    [Network.py]=bed0e56dd1613b443fc52a3f090c09401713617593816594cdd8e1732094ab59
    [dropout.py]=127df4c2f78d54d51487a4f0b4cf90a791d80ab6a208b74276858f305e92aa4e
    [configs/pairwise.yaml]=03ba21d2f798d8f6139530192021f57e44838b07320bda3c62853e28a6162d79
)
for CODE_FILE in Network.py dropout.py configs/pairwise.yaml; do
    proto_download_verified "${NETWORK_BASE}/${CODE_FILE}" "${WEIGHTS_DIR}/RibonanzaNet/${CODE_FILE}" "${CODE_SHA256[$CODE_FILE]}"
done

WEIGHTS_COMMIT="25996e720f25fc3c0c7e9679a45d54ff2d5f5500"
WEIGHTS_BASE="https://raw.githubusercontent.com/DasLab/rnet-inference/${WEIGHTS_COMMIT}/RibonanzaNet-Weights"
# Bundled checkpoint names (RIBONANZANET_BUNDLED_CHECKPOINTS) -> files
proto_download_verified "${WEIGHTS_BASE}/RibonanzaNet.pt" "${WEIGHTS_DIR}/RibonanzaNet.pt" \
    c2aa45c14367863ece52d528d6c353ef40b66f7cb41539c19a042e87c7d3f215

echo "RibonanzaNet setup complete!"
