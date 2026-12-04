#!/bin/bash
# Setup script for the BioPhi (Sapiens + OASis) standalone environment.
#
# BioPhi is not on PyPI, and its conda package pins an old Sapiens whose API BioPhi's own
# releases no longer match. This env installs the pieces directly: ANARCI/abnumber from bioconda,
# Sapiens 1.1.0 (Hugging Face RobertaForMaskedLM weights, fetched into HF_HOME on first use) and
# the BioPhi v1.0.11 source without its web-app dependencies (celery, redis). The OASis 9-mer
# peptide database (Zenodo 5164685, CC-BY-4.0, 6.0 GB gzipped) is downloaded once into the
# weights cache and decompressed there.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up BioPhi standalone environment..."

proto_install_pytorch

echo "Installing ANARCI and abnumber from bioconda..."
"$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -c bioconda -y "abnumber=0.3.2" "numpy<2"

echo "Installing Python dependencies from requirements.txt..."
uv pip install -r requirements.txt

# --no-deps: BioPhi's install_requires include the web app's celery/redis stack; the
# humanization and humanness methods need only what requirements.txt installs.
BIOPHI_COMMIT=524a76ba4f4ad8e9ee5787a7cbb5e50f524597d4  # tag v1.0.11
uv pip install --no-deps "biophi @ git+https://github.com/Merck/BioPhi.git@${BIOPHI_COMMIT}"

python -c "import abnumber, sapiens; from biophi.humanization.methods import humanization, humanness"

# ─── OASis peptide database ─────────────────────────────────────────────────
proto_resolve_weights_dir biophi
OASIS_DB="$WEIGHTS_DIR/OASis_9mers_v1.db"
OASIS_GZ_URL="https://zenodo.org/records/5164685/files/OASis_9mers_v1.db.gz"
OASIS_GZ_MD5="28fa18135b3ef1710970f72b5953cbc5"

fetch_oasis_db() {
    [ -s "$OASIS_DB" ] && return 0
    local gz="$WEIGHTS_DIR/OASis_9mers_v1.db.gz"
    proto_download "$OASIS_GZ_URL" "$gz"
    echo "${OASIS_GZ_MD5}  ${gz}" | md5sum -c - >/dev/null || {
        echo "ERROR: OASis_9mers_v1.db.gz failed its Zenodo md5 check; delete it and re-run." >&2
        return 1
    }
    echo "Decompressing the OASis database (about 20 GB)..."
    gunzip -c "$gz" > "$OASIS_DB.partial"
    mv "$OASIS_DB.partial" "$OASIS_DB"
    rm -f "$gz"
}

if [ -s "$OASIS_DB" ]; then
    echo "OASis database already present at $OASIS_DB"
else
    proto_with_lock --progress "$OASIS_DB.partial" "$WEIGHTS_DIR/.OASis_9mers_v1.db.download.lock" fetch_oasis_db
fi

echo "BioPhi setup complete!"
