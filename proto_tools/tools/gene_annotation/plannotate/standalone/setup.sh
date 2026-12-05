#!/bin/bash
# Install pLannotate 2.0.0 (with BLAST, DIAMOND, Infernal) from bioconda and provision its v2 database bundle.
set -euo pipefail
source standalone_helpers.sh

echo "Installing pLannotate 2.0.0 from bioconda..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "plannotate=2.0.0"

# Database bundle v2 (SnapGene features, FPbase, Swiss-Prot, Rfam 15.1): ~256 MB, ~1.1 GB unpacked.
DB_URL="https://github.com/mmcguffi/pLannotate/releases/download/v2.0.0/plannotate-databases-v2.tar.gz"
DB_SHA256="50b958f1e55119659a5df0eaafbbdfb0f34d29e3e48c8cdb8a50f9a344095589"

proto_resolve_weights_dir plannotate

_provision_databases() {
    proto_recorded_files_complete "$WEIGHTS_DIR" .databases_complete && return 0
    proto_download_verified "$DB_URL" "$WEIGHTS_DIR/plannotate-databases-v2.tar.gz" "$DB_SHA256"
    rm -rf "$WEIGHTS_DIR/BLAST_dbs" "$WEIGHTS_DIR/diamond_dbs" "$WEIGHTS_DIR/infernal_dbs"
    tar -xzf "$WEIGHTS_DIR/plannotate-databases-v2.tar.gz" -C "$WEIGHTS_DIR" --no-same-owner -m
    proto_record_files "$WEIGHTS_DIR" .databases_complete
}

if ! proto_recorded_files_complete "$WEIGHTS_DIR" .databases_complete; then
    proto_with_lock --progress "$WEIGHTS_DIR" "$WEIGHTS_DIR/.databases.extract.lock" _provision_databases
fi

echo "pLannotate setup complete!"
