#!/bin/bash
# Setup script for the Jores 2021 plant promoter CNN standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Jores CNN standalone environment..."

proto_install_pytorch

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

# EUGENe publishes its jores21 models inside one 554 MB zip (Zenodo record 7140083, CC-BY-4.0),
# with the best checkpoint per assay system under jores21/IIT/. Download the zip (its SHA-256 is that
# of the bytes whose MD5 Zenodo lists, 1a88caa5165f564e469c8662250b6ae8), extract the three checkpoints
# under stable names, check them, and delete the zip. Keep in sync with _BUNDLED_CHECKPOINTS in inference.py.
proto_resolve_weights_dir jores_cnn
JORES21_ZIP_URL="https://zenodo.org/records/7140083/files/jores21.zip?download=1"
JORES21_ZIP_SHA256="a633eb3486823414f058a32c51f6a1413670a1d37f4c3ad7d12947fc3413eb25"
declare -A JORES21_MEMBER=(
    ["jores21_leaf_ssHybrid_trial5.ckpt"]="jores21/IIT/leaf/leaf_trial_5/checkpoints/epoch=12-step=5953.ckpt"
    ["jores21_proto_Jores21CNN_trial2.ckpt"]="jores21/IIT/proto/proto_trial_2/checkpoints/epoch=18-step=9119.ckpt"
    ["jores21_combined_Jores21CNN_trial3.ckpt"]="jores21/IIT/combined/combined_trial_3/checkpoints/epoch=19-step=18739.ckpt"
)
declare -A JORES21_SHA256=(
    ["jores21_leaf_ssHybrid_trial5.ckpt"]="4235d95bc0d884f7429daaf9d027df77a2a6ad0955154e8b3fbcb0cd5e9e7dc2"
    ["jores21_proto_Jores21CNN_trial2.ckpt"]="1dcf37fd982c42928fdd0ac3f847eaebc31c744612e23de55b91640565045568"
    ["jores21_combined_Jores21CNN_trial3.ckpt"]="268b604fd43153374287d625fada160bafa2d6b048e2d3fc0bbcd7b488bf8427"
)

_jores21_checkpoints_verified() {
    local name
    for name in "${!JORES21_MEMBER[@]}"; do
        [ "$(proto_sha256 "${WEIGHTS_DIR}/${name}")" = "${JORES21_SHA256[$name]}" ] || return 1
    done
}

_jores21_fetch_checkpoints() {
    _jores21_checkpoints_verified && return 0
    local zip="${WEIGHTS_DIR}/jores21.zip" name
    proto_download_verified "$JORES21_ZIP_URL" "$zip" "$JORES21_ZIP_SHA256"
    for name in "${!JORES21_MEMBER[@]}"; do
        # Extract beside the target and move it into place, so an interrupted extraction is never trusted
        python3 - "$zip" "${JORES21_MEMBER[$name]}" "${WEIGHTS_DIR}/${name}" <<'PY'
import os, shutil, sys, tempfile, zipfile

archive, member, dest = sys.argv[1:4]
fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(dest)}.", suffix=".tmp", dir=os.path.dirname(dest))
with zipfile.ZipFile(archive) as zf, zf.open(member) as src, os.fdopen(fd, "wb") as out:
    shutil.copyfileobj(src, out)
os.replace(tmp, dest)
PY
        if [ "$(proto_sha256 "${WEIGHTS_DIR}/${name}")" != "${JORES21_SHA256[$name]}" ]; then
            echo "ERROR: ${name} extracted from ${zip} failed checksum verification" >&2
            return 1
        fi
    done
    rm -f "$zip"
}

if _jores21_checkpoints_verified; then
    echo "Jores CNN checkpoints already present and verified."
else
    proto_with_lock --progress "$WEIGHTS_DIR" "${WEIGHTS_DIR}/.jores21_checkpoints.extract.lock" _jores21_fetch_checkpoints
fi

echo "Jores CNN setup complete!"
