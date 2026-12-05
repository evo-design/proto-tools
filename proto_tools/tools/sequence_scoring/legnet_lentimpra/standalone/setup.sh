#!/bin/bash
# Setup script for the MPRA-LegNet lentiMPRA standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up MPRA-LegNet lentiMPRA standalone environment..."

proto_install_pytorch

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

# Agarwal et al. 2025 publish the trained MPRA-LegNet models in one 3.5 GB zip (Zenodo record 10558183,
# CC-BY-4.0): per cell type, config.json and 90 cross-validation checkpoints under
# final_dump/models/<cell>/md_shift_reverse_noavg_noch/. Download it (its SHA-256 is that of the bytes
# whose MD5 Zenodo lists, 05118d0edf404a43aeca5e5ca87ec7b3), extract those files into
# agarwal2025/<cell>/, record them, and delete the zip. Keep in sync with _BUNDLED_CHECKPOINTS in inference.py.
proto_resolve_weights_dir legnet_lentimpra
LEGNET_ZIP_URL="https://zenodo.org/records/10558183/files/final_dump.zip?download=1"
LEGNET_ZIP_SHA256="56b7652118f020bd7ba70d19a377f541abb37dbfeafc9fdd647acef28f4765aa"
LEGNET_MODELS_DIR="${WEIGHTS_DIR}/agarwal2025"

_legnet_fetch_models() {
    proto_recorded_files_complete "$LEGNET_MODELS_DIR" && return 0
    local zip="${WEIGHTS_DIR}/final_dump.zip"
    proto_download_verified "$LEGNET_ZIP_URL" "$zip" "$LEGNET_ZIP_SHA256"
    rm -rf "$LEGNET_MODELS_DIR" "${LEGNET_MODELS_DIR}.tmp"
    # Extract into a temp dir and move it into place, so an interrupted extraction is never trusted
    python3 - "$zip" "${LEGNET_MODELS_DIR}.tmp" <<'PY'
import os, re, shutil, sys, zipfile

archive, dest = sys.argv[1:3]
member = re.compile(r"^final_dump/models/(HepG2|K562|WTC11)/md_shift_reverse_noavg_noch/(config\.json|best_model_test\d+_val\d+\.ckpt)$")
counts = {}
with zipfile.ZipFile(archive) as zf:
    for name in zf.namelist():
        match = member.match(name)
        if not match:
            continue
        cell, filename = match.groups()
        os.makedirs(os.path.join(dest, cell), exist_ok=True)
        with zf.open(name) as src, open(os.path.join(dest, cell, filename), "wb") as out:
            shutil.copyfileobj(src, out)
        counts[cell] = counts.get(cell, 0) + 1
# config.json plus 10 test folds x 9 validation folds per cell type
if counts != {"HepG2": 91, "K562": 91, "WTC11": 91}:
    sys.exit(f"ERROR: unexpected MPRA-LegNet files extracted from {archive}: {counts}")
PY
    mv "${LEGNET_MODELS_DIR}.tmp" "$LEGNET_MODELS_DIR"
    proto_record_files "$LEGNET_MODELS_DIR"
    rm -f "$zip"
}

if proto_recorded_files_complete "$LEGNET_MODELS_DIR"; then
    echo "MPRA-LegNet models already present."
else
    proto_with_lock --progress "$WEIGHTS_DIR" "${WEIGHTS_DIR}/.agarwal2025.extract.lock" _legnet_fetch_models
fi

echo "MPRA-LegNet lentiMPRA setup complete!"
