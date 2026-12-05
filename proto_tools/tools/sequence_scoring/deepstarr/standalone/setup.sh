#!/bin/bash
# Setup script for the DeepSTARR standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up DeepSTARR standalone environment..."

# The published models are Keras 2.2.4 JSON + HDF5 files. TensorFlow 2.15 bundles Keras 2.15, whose
# tf.keras still reads them; Keras 3 (TF >= 2.16) cannot. TF 2.15 has no Python 3.12 wheels (see
# python_version.txt). The models are small CNNs, so the env is CPU-only.
uv pip install "${DEEPSTARR_TF_SPEC:-tensorflow-cpu~=2.15.0}"
uv pip install -r requirements.txt

# Bundled checkpoints; keep in sync with _BUNDLED_CHECKPOINTS in inference.py. SHA-256 digests were
# taken from copies whose MD5 matched the Zenodo API's published checksums.
proto_resolve_weights_dir deepstarr

# "deepstarr": de Almeida et al. 2022, Zenodo record 5502060 (CC-BY-4.0).
DEEPSTARR_ZENODO="https://zenodo.org/records/5502060/files"
proto_download_verified "${DEEPSTARR_ZENODO}/DeepSTARR.model.json?download=1" "${WEIGHTS_DIR}/DeepSTARR.model.json" \
    "679a6998e23adcdbb489d11d998eb0132f9e3076fb6cac54e515e26381016291"
proto_download_verified "${DEEPSTARR_ZENODO}/DeepSTARR.model.h5?download=1" "${WEIGHTS_DIR}/DeepSTARR.model.h5" \
    "b1077afeb01570b4e5b79936d1f5ad6725a3499919957492d6ef0ecf8b188b46"

# "enhancer_activity" and "accessibility": de Almeida et al. 2024, Zenodo record 8011697 (CC-BY-4.0).
# Each archive is verified, then only its Model.json/Model.h5 files are unpacked into
# ${WEIGHTS_DIR}/<name>/Results_*/ (the archives nest them under the authors' cluster path).
EMBRYO_ZENODO="https://zenodo.org/records/8011697/files"

_deepstarr_extract_models() {
    local archive="$1" dest="$2" tmp
    proto_recorded_files_complete "$dest" && return 0
    tmp="${dest}.extract.$$"
    rm -rf "$tmp" "$dest"
    mkdir -p "$tmp"
    tar -xzf "$archive" -C "$tmp" --strip-components=7 --wildcards '*/Model.json' '*/Model.h5'
    proto_record_files "$tmp"
    mv "$tmp" "$dest"
}

_deepstarr_fetch_ensemble() {
    local name="$1" sha256="$2" archive="${WEIGHTS_DIR}/.$1.tar.gz"
    proto_recorded_files_complete "${WEIGHTS_DIR}/${name}" && { echo "${name} already present."; return 0; }
    proto_download_verified "${EMBRYO_ZENODO}/${name}.tar.gz?download=1" "$archive" "$sha256"
    proto_with_lock --progress "${WEIGHTS_DIR}/${name}.extract.*" "${WEIGHTS_DIR}/.${name}.extract.lock" \
        _deepstarr_extract_models "$archive" "${WEIGHTS_DIR}/${name}"
    rm -f "$archive"
}

_deepstarr_fetch_ensemble EnhancerActivity_model_files "7280d08dcd07ddf7e3bc99241525e620f62bd522a9fec82fdd07e4a24f20d250"
_deepstarr_fetch_ensemble Accessibility_model_files "08a027ed3e49244c2c3de04c6010625ef3fdb2843bde4f7f03b5fa30f54ccc84"

# Fail fast if the Keras 2 JSON/HDF5 loader path is broken.
python -c "import tensorflow as tf; from tensorflow.keras.models import model_from_json; print('DeepSTARR OK: TF', tf.__version__)"

echo "DeepSTARR setup complete!"
