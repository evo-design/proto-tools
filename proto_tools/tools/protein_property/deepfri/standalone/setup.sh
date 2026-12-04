#!/bin/bash
# Setup script for the DeepFRI standalone environment (CPU TensorFlow).
set -euo pipefail
source standalone_helpers.sh

echo "Setting up DeepFRI standalone environment..."

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

# setup.py pins TensorFlow 2.3 / numpy 1.18, which have no wheels for this Python, so the
# deepfrier package is installed without its declared dependencies (requirements.txt covers them).
DEEPFRI_COMMIT="3bd6c7eae67894ccedbe1117e33b3abe544bca71"
uv pip install --no-deps "DeepFRI @ git+https://github.com/flatironinstitute/DeepFRI.git@${DEEPFRI_COMMIT}"

# ============================================================================
# Model weights: the "newest" DeepFRI release. Only the sequence-only DeepCNN heads
# (and their term vocabularies) are kept; the GCN heads are not used by this toolkit.
# ============================================================================
proto_resolve_weights_dir deepfri

ARCHIVE="${WEIGHTS_DIR}/newest_trained_models.tar.gz"
DEST="${WEIGHTS_DIR}/newest_trained_models"
if proto_recorded_files_complete "$DEST"; then
    echo "DeepFRI DeepCNN models already present."
else
    proto_download_verified \
        "https://users.flatironinstitute.org/~renfrew/DeepFRI_data/newest_trained_models.tar.gz" \
        "$ARCHIVE" \
        5eeb6de4962910b1e25efe963f6ae7fcad898bd5c519e2c387e171fc5993733c
    rm -rf "$DEST"
    mkdir -p "$DEST"
    tar -xzf "$ARCHIVE" -C "$DEST" --strip-components=1 --wildcards 'trained_models/DeepCNN-MERGED_*'
    proto_record_files "$DEST"
    rm -f "$ARCHIVE"
fi

echo "DeepFRI setup complete!"
