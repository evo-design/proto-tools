#!/bin/bash
# Install the numpy/TensorFlow runtime and download the DeepSpCas9 and Seq-deepCpf1 weights.
set -euo pipefail
source standalone_helpers.sh

echo "Installing Python dependencies..."
uv pip install -r requirements.txt

proto_resolve_weights_dir deep_nuclease

# DeepSpCas9 checkpoint from genet-models (MIT), pinned to a commit.
GENET_MODELS="https://raw.githubusercontent.com/Goosang-Yu/genet-models/0a386c56ad8a2a8a2ee6cd00b5ab0188243061ae/genet_models/DeepSpCas9"
SPCAS9="PreTrain-Final-3-5-7-100-70-40-0.001-550-80-60"
proto_download_verified "$GENET_MODELS/$SPCAS9.index" "$WEIGHTS_DIR/$SPCAS9.index" \
    "042104c20ce70b4a334e568433ebf79dc80e36329fc0f238ce6deab60355a61c"
proto_download_verified "$GENET_MODELS/$SPCAS9.data-00000-of-00001" "$WEIGHTS_DIR/$SPCAS9.data-00000-of-00001" \
    "bc126d09b761594fe3a4e800269ad7cbc4e4fd9bfe7254bec958caf7f527488f"

# Seq-deepCpf1 weights from the authors' Paired-Library repository (no license declared), pinned to a commit.
# The same file ships as Supplementary Software with Kim et al. 2018 (Nat. Biotechnol.).
PAIRED_LIBRARY="https://raw.githubusercontent.com/MyungjaeSong/Paired-Library/dca76241182e29212d9b180f1c08f069da144d54/DeepCpf1/weights"
proto_download_verified "$PAIRED_LIBRARY/Seq_deepCpf1_weights.h5" "$WEIGHTS_DIR/Seq_deepCpf1_weights.h5" \
    "120d8e1cf92c9d00703c1f87cb8b1ad1e17dce7535cab674c0fa45e38d1ffbe3"

echo "deep_nuclease setup complete!"
