#!/bin/bash
# Install DefenseFinder 3.0.0 with HMMER 3.4, and the defense-finder-models 3.1.0 and CasFinder 3.1.0 model packages.
set -euo pipefail
source standalone_helpers.sh

echo "Installing HMMER from bioconda..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "hmmer>=3.4"

echo "Installing DefenseFinder..."
uv pip install -r requirements.txt

# Model packages, pinned by tag and checked against the SHA-256 of the GitHub tag archive.
DF_MODELS_URL="https://codeload.github.com/mdmparis/defense-finder-models/tar.gz/refs/tags/3.1.0"
DF_MODELS_SHA256="0883eb749da8f44fce104c5cd538dc4c7cea00277a5aa9068b03653a26c94830"
CASFINDER_URL="https://codeload.github.com/macsy-models/CasFinder/tar.gz/refs/tags/3.1.0"
CASFINDER_SHA256="f3c5196565e632bfebcaec3a05095420e182d11518aa444436e5dfd7f4425bb5"

proto_resolve_weights_dir defensefinder

_install_package() {
    local name="$1" url="$2" sha256="$3"
    local dest="$WEIGHTS_DIR/models/$name"
    proto_recorded_files_complete "$dest" && return 0
    proto_download_verified "$url" "$WEIGHTS_DIR/$name-3.1.0.tar.gz" "$sha256"
    rm -rf "$dest" && mkdir -p "$dest"
    tar -xzf "$WEIGHTS_DIR/$name-3.1.0.tar.gz" -C "$dest" --strip-components=1
    proto_record_files "$dest"
}

for spec in "defense-finder-models|$DF_MODELS_URL|$DF_MODELS_SHA256" "CasFinder|$CASFINDER_URL|$CASFINDER_SHA256"; do
    IFS='|' read -r name url sha256 <<< "$spec"
    if ! proto_recorded_files_complete "$WEIGHTS_DIR/models/$name"; then
        proto_with_lock --progress "$WEIGHTS_DIR/models/$name" "$WEIGHTS_DIR/models/.$name.extract.lock" \
            _install_package "$name" "$url" "$sha256"
    fi
done

echo "DefenseFinder setup complete!"
