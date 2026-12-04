#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

echo "Setting up DeepSilencer standalone environment..."

# Upstream trained with Keras 2.3.1 on TensorFlow 1.15. TF 2.15 is the last release whose bundled
# Keras is Keras 2; run.py rebuilds the network in tf.keras and loads the HDF5 weights itself.
# DeepSilencer is a small CPU model, so the CPU wheel is installed on every host.
uv pip install "${DEEPSILENCER_TF_SPEC:-tensorflow-cpu~=2.15.0}"
uv pip install -r requirements.txt

# The bundled weights ("kmer_seq", "kmer_seq_self_projection") ship in the Apache-2.0 upstream repo.
# Keep in sync with _BUNDLED_CHECKPOINTS in run.py.
proto_resolve_weights_dir deepsilencer
DEEPSILENCER_MODELS="https://raw.githubusercontent.com/xy-chen16/DeepSilencer/c4274cdac5eecee8f11eeb5cb5d17b55652fd4bc/model"
proto_download_verified "${DEEPSILENCER_MODELS}/kmer_seq.h5" \
    "${WEIGHTS_DIR}/kmer_seq.h5" \
    "79a093b21dc4e260a5106be64700c603d884ea291ab433a1411d829d57388705"
proto_download_verified "${DEEPSILENCER_MODELS}/kmer_seq_self_projection.h5" \
    "${WEIGHTS_DIR}/kmer_seq_self_projection.h5" \
    "1151ea69db7390f77bb41f429430e65a568efc66311c72d3dc680a02f8cfa8b6"

python -c "import tensorflow as tf, h5py; print('DeepSilencer OK: TF', tf.__version__, 'h5py', h5py.__version__)"
echo "DeepSilencer setup complete!"
