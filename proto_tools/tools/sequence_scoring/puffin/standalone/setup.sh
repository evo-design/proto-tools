#!/bin/bash
# Setup script for Puffin standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Puffin standalone environment..."

proto_install_pytorch

# selene-sdk pulls pytabix, whose sdist-built C extension needs zlib.h.
"$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -y zlib

echo "Installing remaining dependencies..."
if [ "$(uname -m)" = "aarch64" ]; then
    # selene-sdk caps torch<=2.3.1, which has no aarch64 CUDA wheel. Puffin only uses
    # selene_sdk.sequences, so keep the torch proto_install_pytorch installed.
    uv pip install -r requirements.txt --override "$(proto_uv_override_file torch)"
else
    uv pip install -r requirements.txt
fi

# ============================================================================
# Clone the upstream Puffin repo so the Puffin class can be imported and so
# the bundled puffin.pth weights file (in resources/) is on disk.
# ============================================================================
proto_resolve_weights_dir puffin
PUFFIN_REPO_DIR="$WEIGHTS_DIR/puffin_repo"
PUFFIN_COMMIT="9bc81eb922f44556879d1d2afd4c757a1d6c291e"

echo "Checking out pinned Puffin commit ${PUFFIN_COMMIT}..."
# Restores any repo file a purge deleted, puffin.pth included
proto_ensure_git_checkout https://github.com/jzhoulab/puffin.git "$PUFFIN_REPO_DIR" "$PUFFIN_COMMIT"

echo "Puffin setup complete!"
