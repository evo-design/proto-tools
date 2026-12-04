#!/bin/bash
# Setup script for the ChromBPNet toolkit (ENCODE ChromBPNet and BPNet models)
set -euo pipefail
source standalone_helpers.sh

echo "Setting up ChromBPNet standalone environment..."

# The ENCODE models are Keras 2 .h5 files. TensorFlow 2.15 is the last release that bundles
# Keras 2 (Keras 3 in TF>=2.16 cannot load them), and its wheels stop at Python 3.11
# (see python_version.txt). DETECTED_COMPUTE_PLATFORM is injected by compute_deps.py.
TF_SPEC="${CHROMBPNET_TF_SPEC:-tensorflow~=2.15.0}"
if [ "${DETECTED_COMPUTE_PLATFORM:-cpu}" = "cuda" ]; then
    echo "GPU detected; installing tensorflow[and-cuda]~=2.15.0"
    uv pip install "tensorflow[and-cuda]~=2.15.0"
else
    echo "CPU-only; installing ${TF_SPEC}"
    uv pip install "${TF_SPEC}"
fi
uv pip install -r requirements.txt

# Models are downloaded per call at their pinned revision (standalone/inference.py), so
# nothing is fetched here. Fail fast if the Keras 2 .h5 loader is missing.
python -c "import tensorflow as tf, keras; assert keras.__version__.startswith('2.'), keras.__version__; print('ChromBPNet OK: TF', tf.__version__, 'Keras', keras.__version__)"

echo "ChromBPNet setup complete!"
