#!/bin/bash
# Setup script for the ImmuneBuilder (ABodyBuilder2, NanoBodyBuilder2) standalone environment.
#
# ImmuneBuilder numbers chains with ANARCI (HMMER), predicts with PyTorch and refines with
# OpenMM. Its antibody and nanobody weights (Zenodo 7258553, CC-BY-4.0) are downloaded into the
# weights cache and verified here, rather than into the package directory on first use.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up ImmuneBuilder standalone environment..."

proto_install_pytorch

echo "Installing ANARCI and HMMER from conda..."
"$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -c bioconda -y "anarci=2024.05.21" "hmmer=3.4"

echo "Installing Python dependencies from requirements.txt..."
uv pip install -r requirements.txt

# ─── Weights ────────────────────────────────────────────────────────────────
proto_resolve_weights_dir immunebuilder
ZENODO=https://zenodo.org/records/7258553/files
declare -A MODEL_SHA256=(
    [antibody_model_1]=ecefff604457a105fe405dcca44a76b046609ff2ac3c355329974659f6881e09
    [antibody_model_2]=91dd9f5ebca8cc68f292d3a40ccdbc8a86974e7cebc4853e19565ecb8a8d508b
    [antibody_model_3]=33085a728cfb1059d9e817b785a21f1dda74eff8f083a0c2a033ae88bdbdcd45
    [antibody_model_4]=e2d666a22b1f0a7219baec778e67f36e448ad0cd8eed8dae044af20eec163a04
    [nanobody_model_1]=2f8f398a95e2fd3fe38527415471a60346cb131864a1a4ef081e11816d74e995
    [nanobody_model_2]=41c163511ad20d1aa67fbd50f64ced9a25381d0618847b16a19d5e14df73297e
    [nanobody_model_3]=8de57b3f0b6b89acb0e87fc7b647522666dd90e86ed3138417cbcd785c982c4d
    [nanobody_model_4]=96f3cfba8de00e4c833bc73efa821f6022ed65e951a4289c7e3b5409527964e0
)
for model in "${!MODEL_SHA256[@]}"; do
    proto_download_verified "$ZENODO/$model?download=1" "$WEIGHTS_DIR/$model" "${MODEL_SHA256[$model]}"
done

echo "Verifying ImmuneBuilder installation..."
python -c "from ImmuneBuilder import ABodyBuilder2, NanoBodyBuilder2; import anarci, openmm, pdbfixer"

echo "ImmuneBuilder setup complete!"
