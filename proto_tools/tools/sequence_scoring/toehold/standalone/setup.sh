#!/bin/bash
# Setup script for the toehold switch standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up toehold switch standalone environment..."

# TensorFlow 2.15 bundles Keras 2, which loads the original Keras 2.2-era .h5 models (Keras 3
# cannot). Its wheels support Python 3.9-3.11 only (see python_version.txt). The models are
# small, so the CPU build is used everywhere.
uv pip install -r requirements.txt

proto_resolve_weights_dir toehold
# Valeri et al. 2020 (GPL-3.0), figure 2 final model, pinned to a commit and a SHA-256.
VALERI="https://raw.githubusercontent.com/midas-wyss/engineered-riboregulator-ML/c297a2bd70b58728f463ae2609832f459afd9c86/clean_figures/fig2/trained_model"
proto_download_verified "${VALERI}/final_trained_model.h5" "${WEIGHTS_DIR}/final_trained_model.h5" \
    cba909d906053c4c840791071d2f2e44f1d65545b8b22dbe6d2bcda2b4cc9822
proto_download_verified "${VALERI}/final_trained_model_weights.h5" "${WEIGHTS_DIR}/final_trained_model_weights.h5" \
    4f4a94e7c3cb6c703f927d0d5e2b8c9d77986708daa369a5c509b984a246c0b8
# Angenent-Mari et al. 2020 (MIT), pre-trained one-hot networks (Git LFS objects).
ANGENENT="https://media.githubusercontent.com/media/lrsoenksen/CL_RNA_SynthBio/b94078f8c859d6044b6bfbe22b4c6005921d5a71/models/pre-trained"
proto_download_verified "${ANGENENT}/model_CNN_OneHot_Regression_148nt.h5" \
    "${WEIGHTS_DIR}/model_CNN_OneHot_Regression_148nt.h5" \
    c728c630b62d2683d248d80e86cd5c9acda670515ee90b5ec3ac82efe25f3300
proto_download_verified "${ANGENENT}/model_MLP_OneHot_Regression_148nt.h5" \
    "${WEIGHTS_DIR}/model_MLP_OneHot_Regression_148nt.h5" \
    8094bd9ba99b1dfd15c74285f1bd614ea0814d6935b3174fb674885b02bfb9a4

python -c "import tensorflow as tf; print('Toehold OK: TF', tf.__version__)"
echo "Toehold setup complete!"
