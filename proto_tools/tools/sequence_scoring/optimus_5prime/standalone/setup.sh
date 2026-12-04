#!/bin/bash
# Setup script for Optimus 5-Prime standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Optimus 5-Prime standalone environment..."

# TensorFlow 2.15 bundles Keras 2, which loads the original Keras .hdf5 models (Keras 3 cannot).
# Its wheels support Python 3.9-3.11 only (see python_version.txt). The models are small CNNs,
# so the CPU build is used everywhere.
uv pip install -r requirements.txt

# Bundled checkpoint names (Optimus5PrimeCheckpoint) -> files, pinned to a commit and a SHA-256.
proto_resolve_weights_dir optimus_5prime
COMMIT="d53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe"
BASE="https://raw.githubusercontent.com/pjsample/human_5utr_modeling/${COMMIT}/modeling/saved_models"
declare -A MODEL_SHA256=(
    [main_MRL_model.hdf5]=94b4d0badc08fb9456134492d0ceb258aa9802fefd27d334254a264b3594edf5
    [retrained_main_MRL_model.hdf5]=ebfe28baad7320ed6da9db5e504578432a3455c62f21483210f33dc1e41f9e31
    [Varying_length_25to100_model.hdf5]=1aa38b2373a3671b0da4f14ed1473b2b2404367930c6ba2b013a621c11b5dee9
)
for MODEL_FILE in main_MRL_model.hdf5 retrained_main_MRL_model.hdf5 Varying_length_25to100_model.hdf5; do
    proto_download_verified "${BASE}/${MODEL_FILE}" "${WEIGHTS_DIR}/${MODEL_FILE}" "${MODEL_SHA256[$MODEL_FILE]}"
done

python -c "import tensorflow as tf; print('Optimus 5-Prime OK: TF', tf.__version__)"
echo "Optimus 5-Prime setup complete!"
