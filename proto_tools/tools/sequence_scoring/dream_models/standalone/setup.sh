#!/bin/bash
# Setup script for the DREAM challenge models standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up DREAM models standalone environment..."

proto_install_pytorch

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

# Bundled weights. Keep in sync with _LEGNET_BUNDLED in inference.py.
proto_resolve_weights_dir dream_models

# LegNet as submitted to DREAM 2022 by autosome.org (MIT), from the pinned autosome-ru/LegNet commit.
LEGNET_COMMIT="a2cdc76f6a29f397c4b4f6f3e6d7a69f2907c64f"
proto_download_verified \
    "https://raw.githubusercontent.com/autosome-ru/LegNet/${LEGNET_COMMIT}/models/dream2022/model_80.pth" \
    "${WEIGHTS_DIR}/legnet_dream2022_model_80.pth" \
    "5374386da5d3d221bd45b24ac54c322109fb2a20403beba937c6604fc32cdd58"

echo "DREAM models setup complete!"
