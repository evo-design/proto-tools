#!/bin/bash
# Setup script for the CLEAN standalone environment.
#
# CLEAN's code and pretrained weights are released by the University of Illinois under a
# non-exclusive research-use license (no commercial use; see ../license.yaml). Both are public
# downloads, so they are fetched here: the code from the pinned GitHub commit, the weights from
# the Google Drive archive linked in the upstream README. ESM-1b, which CLEAN embeds sequences
# with, comes from fair-esm's public bucket (MIT).
set -euo pipefail
source standalone_helpers.sh

echo "Setting up CLEAN standalone environment..."

proto_install_pytorch

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

proto_resolve_weights_dir clean

# Upstream code: the model, cluster-center, max-separation and GMM-confidence functions, plus the
# split100/split70 training labels in app/data/ that the pretrained embeddings are ordered by.
CLEAN_COMMIT="f2bf2a4f497fa2cc87dac2a1bb314fee587c0a15"
proto_ensure_git_checkout https://github.com/tttianhao/CLEAN.git "$WEIGHTS_DIR/CLEAN_repo" "$CLEAN_COMMIT"

# ESM-1b (esm1b_t33_650M_UR50S), loaded with fair-esm's load_model_and_alphabet_local, which also
# reads the contact-regression file beside it.
proto_download_verified "https://dl.fbaipublicfiles.com/fair-esm/models/esm1b_t33_650M_UR50S.pt" \
    "$WEIGHTS_DIR/esm1b_t33_650M_UR50S.pt" \
    "0569754efaff7dcb7e068c27367bc73f10afb4b450ea30aac30d9bc60783a8b1"
proto_download_verified "https://dl.fbaipublicfiles.com/fair-esm/regression/esm1b_t33_650M_UR50S-contact-regression.pt" \
    "$WEIGHTS_DIR/esm1b_t33_650M_UR50S-contact-regression.pt" \
    "77193a8814f0db0b36a03aebb1a311adc6b4745f463c04839defc15407bbb28a"

# CLEAN pretrained archive (Google Drive 1kwYd4VtzYuMvJMWXy6Vks91DSUAOcKpZ): split100/split70
# projection weights, precomputed training embeddings (100.pt, 70.pt) and the GMM ensemble.
# Its files sit under a "CLEAN_pretrained (2)/" folder, flattened into pretrained/.
CLEAN_PRETRAINED_GDRIVE_ID="1kwYd4VtzYuMvJMWXy6Vks91DSUAOcKpZ"
CLEAN_PRETRAINED_SHA256="c1db3cde704cd1f1c40b06e01924060bdbb45e3659e2f41e9d9a3d6cd383ad3a"
CLEAN_PRETRAINED_DIR="$WEIGHTS_DIR/pretrained"

_fetch_clean_pretrained() {
    if proto_recorded_files_complete "$CLEAN_PRETRAINED_DIR"; then
        return 0
    fi
    local archive="$WEIGHTS_DIR/.pretrained.zip.tmp"
    echo "Downloading CLEAN pretrained weights from Google Drive..."
    proto_download_gdrive "$CLEAN_PRETRAINED_GDRIVE_ID" "$archive"
    if [ "$(proto_sha256 "$archive")" != "$CLEAN_PRETRAINED_SHA256" ]; then
        rm -f "$archive"
        echo "ERROR: CLEAN pretrained archive failed its SHA-256 check" >&2
        return 1
    fi
    rm -rf "$CLEAN_PRETRAINED_DIR"
    mkdir -p "$CLEAN_PRETRAINED_DIR"
    python - "$archive" "$CLEAN_PRETRAINED_DIR" <<'PY'
import os, shutil, sys, zipfile

archive, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(archive) as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        with zf.open(info) as src, open(os.path.join(dest, os.path.basename(info.filename)), "wb") as out:
            shutil.copyfileobj(src, out)
PY
    rm -f "$archive"
    proto_record_files "$CLEAN_PRETRAINED_DIR"
}

if ! proto_recorded_files_complete "$CLEAN_PRETRAINED_DIR"; then
    proto_with_lock --progress "$WEIGHTS_DIR/.pretrained.zip.tmp" \
        "$WEIGHTS_DIR/.pretrained.extract.lock" _fetch_clean_pretrained
fi

echo "CLEAN setup complete!"
