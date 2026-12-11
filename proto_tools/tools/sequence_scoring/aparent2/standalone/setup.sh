#!/bin/bash
# Setup script for APARENT2 standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up APARENT2 standalone environment..."

# The worker runs the published Keras ResNet as a NumPy forward pass, reading the .h5 weights with h5py,
# so no deep learning framework is installed.
uv pip install -r requirements.txt

# Bundled checkpoint names (Aparent2Checkpoint) -> files, pinned to a commit and a SHA-256.
proto_resolve_weights_dir aparent2
COMMIT="a745736a4d9fbe411d1869200f2596a02f875532"
BASE="https://raw.githubusercontent.com/johli/aparent-resnet/${COMMIT}/saved_models"
MODEL_FILE="aparent_all_libs_resnet_no_clinvar_wt_ep_5.h5"
MODEL_SHA256="646fb5829ef88b043094137918ccee8ecc2a9451575e2e026a6e15e30947b99a"
proto_download_verified "${BASE}/${MODEL_FILE}" "${WEIGHTS_DIR}/${MODEL_FILE}" "${MODEL_SHA256}"

python -c "import h5py, numpy; print('APARENT2 OK: numpy', numpy.__version__, 'h5py', h5py.__version__)"
echo "APARENT2 setup complete!"
