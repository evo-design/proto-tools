#!/bin/bash
# Install TensorFlow, ViennaRNA and Biopython, then fetch the CRISPRon 1.0 models and the CRISPRoff 1.1.2 energy model.
set -euo pipefail
source standalone_helpers.sh

echo "Installing Python dependencies..."
uv pip install -r requirements.txt

proto_resolve_weights_dir crispron

# CRISPRon models (AGPL-3.0-or-later), from the authors' repository at a pinned commit.
CRISPRON_REPO="https://github.com/RTH-tools/crispron.git"
CRISPRON_COMMIT="7a6af8ef19501a38c1d50ec4b5d81126f99661a4"
proto_ensure_git_checkout "$CRISPRON_REPO" "$WEIGHTS_DIR/crispron_repo" "$CRISPRON_COMMIT"

# CRISPRoff 1.1.2 pipeline and duplex energy parameters (GPL-3.0-or-later), checked against the release tarball's SHA-256.
CRISPROFF_URL="https://rth.dk/resources/crispr/crisproff/downloads/crisproff-1.1.2.tar.gz"
CRISPROFF_SHA256="bb82cc905dfef5c11cedbee96b91dfd7e617c69a8144036c0f92bb02e843b3f1"
CRISPROFF_DIR="$WEIGHTS_DIR/crisproff-1.1.2"

_install_crisproff() {
    proto_recorded_files_complete "$CRISPROFF_DIR" && return 0
    proto_download_verified "$CRISPROFF_URL" "$WEIGHTS_DIR/crisproff-1.1.2.tar.gz" "$CRISPROFF_SHA256"
    rm -rf "$CRISPROFF_DIR" && mkdir -p "$CRISPROFF_DIR"
    tar -xzf "$WEIGHTS_DIR/crisproff-1.1.2.tar.gz" -C "$CRISPROFF_DIR" --strip-components=1 \
        crisproff-1.1.2/CRISPRspec_CRISPRoff_pipeline.py crisproff-1.1.2/energy_dics.pkl crisproff-1.1.2/LICENSE
    proto_record_files "$CRISPROFF_DIR"
}

if ! proto_recorded_files_complete "$CRISPROFF_DIR"; then
    proto_with_lock --progress "$CRISPROFF_DIR" "$WEIGHTS_DIR/.crisproff.extract.lock" _install_crisproff
fi

echo "CRISPRon setup complete!"
