#!/bin/bash
# Setup script for the TemStaPro standalone environment.
#
# The ProtT5-XL encoder (Rostlab/prot_t5_xl_half_uniref50-enc) is fetched from Hugging Face on
# first use. The threshold classifiers ship in the upstream repository, which is checked out at a
# pinned commit into the toolkit's weights folder.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up TemStaPro standalone environment..."

proto_install_pytorch

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

proto_resolve_weights_dir temstapro
TEMSTAPRO_COMMIT="25d5b69df8d017a6e914402f4554d1b637c106f7"
echo "Checking out pinned TemStaPro commit ${TEMSTAPRO_COMMIT}..."
# Restores any classifier file a purge deleted
proto_ensure_git_checkout https://github.com/ievapudz/TemStaPro.git "$WEIGHTS_DIR/TemStaPro" "$TEMSTAPRO_COMMIT"

echo "TemStaPro setup complete!"
