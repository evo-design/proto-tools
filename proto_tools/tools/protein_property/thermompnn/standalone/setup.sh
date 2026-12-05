#!/bin/bash
# Setup script for the ThermoMPNN standalone environment.
#
# Upstream ThermoMPNN is not a pip package. The three source files the model needs are fetched
# into the env from a pinned commit, and the trained checkpoint plus the vanilla ProteinMPNN
# encoder weights it builds on (both MIT, shipped in the upstream repository) into the toolkit's
# weights directory, each checked against its SHA-256.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up ThermoMPNN standalone environment..."

proto_install_pytorch

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

THERMOMPNN_COMMIT="370f76ec62bd929f7425e311d8df04a0d094990f"
RAW="https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/${THERMOMPNN_COMMIT}"

SRC_DIR="${VENV_PATH}/thermompnn_src"
mkdir -p "$SRC_DIR"
proto_download_verified "${RAW}/transfer_model.py" "${SRC_DIR}/transfer_model.py" \
    cddf49a119316785aca7e2653d25ebc37a436fda7655a43b7f634040e6dd92e2
proto_download_verified "${RAW}/protein_mpnn_utils.py" "${SRC_DIR}/protein_mpnn_utils.py" \
    3bbcb4342482438bb5d4ebe6509d514490dfce804617865fa55ffdcbda2fea12
proto_download_verified "${RAW}/model_utils.py" "${SRC_DIR}/model_utils.py" \
    20d941bd3e1b94c150a267609c237ee0c920df5dadaa2ce682c5ddb20482bbbe

proto_resolve_weights_dir thermompnn
mkdir -p "${WEIGHTS_DIR}/vanilla_model_weights"
proto_download_verified "${RAW}/models/thermoMPNN_default.pt" "${WEIGHTS_DIR}/thermoMPNN_default.pt" \
    af449118ccfb4e34971d802321907ed82a8a035ae80f055bf8fc56009a4a838a
proto_download_verified "${RAW}/vanilla_model_weights/v_48_020.pt" "${WEIGHTS_DIR}/vanilla_model_weights/v_48_020.pt" \
    c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd

echo "ThermoMPNN setup complete!"
