#!/bin/bash
# Setup script for the GRACE standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up GRACE standalone environment..."

proto_install_pytorch

# GRACE (Jingyu-Fan/GRACE, MIT) is installed from GitHub at a pinned commit; it pulls lightning, einops,
# numpy and pandas (the repository is not on PyPI).
echo "Installing GRACE and remaining dependencies..."
uv pip install -r requirements.txt

# The trained models live in the same repository at the same commit (assets/models), one 5.3 MB
# checkpoint per cell type. Download them into fan2026/ and check each SHA-256. Keep in sync with
# _BUNDLED_CHECKPOINTS in inference.py.
proto_resolve_weights_dir grace
GRACE_COMMIT="3e44cd75beaa58758e2e8ea5d1b77326860dfa0e"
GRACE_MODELS_URL="https://raw.githubusercontent.com/Jingyu-Fan/GRACE/${GRACE_COMMIT}/assets/models"
GRACE_MODELS_DIR="${WEIGHTS_DIR}/fan2026"
proto_download_verified "${GRACE_MODELS_URL}/GRACE_model.K562.ckpt" "${GRACE_MODELS_DIR}/GRACE_model.K562.ckpt" \
    "ac6b5535c9e852259f6f103e0554efe49a5c5cb4b505c6daf78d4437b0390f90"
proto_download_verified "${GRACE_MODELS_URL}/GRACE_model.GM12878.ckpt" "${GRACE_MODELS_DIR}/GRACE_model.GM12878.ckpt" \
    "b3a3986ac77c10cb85914bc83cf976160628f4110241dc6c42cffbc526255474"

echo "GRACE setup complete!"
