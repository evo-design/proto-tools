#!/bin/bash
# Setup script for the S4PRED standalone environment.
#
# The upstream repository (GPL-3.0) provides the network definition and residue encoding, so it
# is checked out at a pinned commit rather than vendored. The five ensemble weight files come
# from the PSIPRED group's public server as one tarball, verified against its SHA-256 before
# extraction (upstream publishes MD5 e04ad7d10b61551f7e07a86b65bb88dc for the same file).
set -euo pipefail
source standalone_helpers.sh

echo "Setting up S4PRED standalone environment..."

proto_install_pytorch

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

proto_resolve_weights_dir s4pred

S4PRED_COMMIT="7f309dfc9a8155efdf30113fb4cb0affb40aeb7e"  # tag v1.2.1
echo "Checking out pinned S4PRED commit ${S4PRED_COMMIT}..."
proto_ensure_git_checkout https://github.com/psipred/s4pred.git "$WEIGHTS_DIR/s4pred_repo" "$S4PRED_COMMIT"

S4PRED_WEIGHTS_URL="http://bioinfadmin.cs.ucl.ac.uk/downloads/s4pred/weights.tar.gz"
S4PRED_WEIGHTS_SHA256="6a91e887c01bac41b11249ae098fe0d43bcb9e3e15c746758a24a3299fe20283"
if proto_recorded_files_complete "$WEIGHTS_DIR/weights"; then
    echo "S4PRED weights already present."
else
    proto_download_verified "$S4PRED_WEIGHTS_URL" "$WEIGHTS_DIR/weights.tar.gz" "$S4PRED_WEIGHTS_SHA256"
    echo "Extracting S4PRED weights..."
    rm -rf "$WEIGHTS_DIR/weights"
    # The tarball holds a single top-level weights/ directory with weights_1.pt ... weights_5.pt.
    tar -xzf "$WEIGHTS_DIR/weights.tar.gz" -C "$WEIGHTS_DIR"
    for index in 1 2 3 4 5; do
        [ -s "$WEIGHTS_DIR/weights/weights_${index}.pt" ] || {
            echo "ERROR: weights_${index}.pt missing after extracting weights.tar.gz" >&2
            exit 1
        }
    done
    proto_record_files "$WEIGHTS_DIR/weights"
    rm -f "$WEIGHTS_DIR/weights.tar.gz"
fi

echo "S4PRED setup complete!"
