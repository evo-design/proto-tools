#!/bin/bash
# SAPIENs: TensorFlow 2.15 plus the ten published ensemble weight files from a pinned commit.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up SAPIENs (uASPIre RBS) standalone environment..."
# The models are tiny, so the CPU build is used everywhere.
uv pip install "tensorflow-cpu~=2.15.0"
uv pip install -r requirements.txt

SAPIENS_COMMIT="316a562e85379b03ba3bea8f5149391f59c581ed"
BASE_URL="https://raw.githubusercontent.com/BorgwardtLab/SAPIENs/${SAPIENS_COMMIT}/code/trained_model/weights"
proto_resolve_weights_dir sapiens_rbs
while read -r name sha256; do
    proto_download_verified "${BASE_URL}/${name}" "$WEIGHTS_DIR/${name}" "$sha256"
done <<'WEIGHTS'
model1_ens10_eval52.h5 332e6008be16d6842bb211ba79c3f8839b41428e699a26c92b1c33350684dfda
model1_ens20_eval52.h5 31c86de3aaed5e0c74d0d6aad14f42151b2b72b7583313bde4aa7f5bec05a593
model1_ens30_eval52.h5 ddca3dc43c841a5b9f5cef247ea0889c9eae33b03f11338f7a449630aa121344
model1_ens40_eval52.h5 8bccd85eb723732815a8f1f1e10512946964d49a6db61d2ea4d2d014395b0433
model1_ens50_eval52.h5 5de9222ba60e36df63b1c3fb4ac08446b54ee223cac19ed181f77e077769d003
model2_ens10_eval52.h5 6cf773eb1f9d9cca11683dc5e1d05e32d4a580a9fc8f17c26df120abc03d39eb
model2_ens20_eval52.h5 9a2611754102d2fa60be8d57ba98d0e9c38a0b2585484435aaee198cdf7e426c
model2_ens30_eval52.h5 d35ff7ad92ce3b7fb84b50a7b720d347276444d0566b782d411545c7554be502
model2_ens40_eval52.h5 f8b80b864f318450ba003aba15d1142023ef576afe650a43d61c02b729b350fa
model2_ens50_eval52.h5 5fef822fe2307518e423e0a5c3db784baea52cd1bd03084cb0485081259fb460
WEIGHTS

python -c "import tensorflow as tf, h5py; print('SAPIENs OK: TF', tf.__version__)"
echo "SAPIENs setup complete!"
