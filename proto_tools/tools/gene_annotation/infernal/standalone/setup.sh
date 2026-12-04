#!/bin/bash
# Install Infernal 1.1.5 from bioconda and provision the pressed Rfam 15.1 CM database ("rfam").
set -euo pipefail
source standalone_helpers.sh

echo "Installing Infernal 1.1.5 from bioconda..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "infernal=1.1.5"

# Rfam 15.1 covariance models (CC0-1.0): 4,227 families, ~46 MB gzipped, ~690 MB once pressed.
RFAM_URL="https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/Rfam.cm.gz"
RFAM_SHA256="e2e636e9ce138dae506769aa74d067ce35466e94002818cfe125ea2a3cab8168"

proto_resolve_weights_dir infernal

_provision_rfam() {
    proto_recorded_files_complete "$WEIGHTS_DIR" .rfam_complete && return 0
    proto_download_verified "$RFAM_URL" "$WEIGHTS_DIR/Rfam.cm.gz" "$RFAM_SHA256"
    rm -f "$WEIGHTS_DIR"/Rfam.cm.i1?
    gunzip -c "$WEIGHTS_DIR/Rfam.cm.gz" > "$WEIGHTS_DIR/Rfam.cm.tmp"
    mv -f "$WEIGHTS_DIR/Rfam.cm.tmp" "$WEIGHTS_DIR/Rfam.cm"
    echo "Pressing Rfam covariance models..."
    "$VENV_PATH/bin/cmpress" "$WEIGHTS_DIR/Rfam.cm"
    proto_record_files "$WEIGHTS_DIR" .rfam_complete
}

if ! proto_recorded_files_complete "$WEIGHTS_DIR" .rfam_complete; then
    proto_with_lock --progress "$WEIGHTS_DIR" "$WEIGHTS_DIR/.rfam.extract.lock" _provision_rfam
fi

echo "Infernal setup complete!"
