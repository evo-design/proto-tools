#!/bin/bash
# Setup script for the RibonanzaNet2 standalone environment.
#
# RibonanzaNet2 is user-staged: the model (MIT) is distributed only through Kaggle, which needs a
# signed-in account to download, so it is NOT auto-downloaded. Stage the Kaggle model
# shujun717/ribonanzanet2/PyTorch/alpha/1 (and, for secondary structure, the dataset
# shujun717/rnet2-alpha-ss-weights under ss/) once (see the toolkit's SETUP.md) in the managed
# cache, or point PROTO_RIBONANZANET2_WEIGHTS_DIR at them.
set -euo pipefail
source standalone_helpers.sh

# ─── Fail-fast staging precheck ─────────────────────────────────────────────
proto_resolve_weights_dir ribonanzanet2   # sets $WEIGHTS_DIR (default cache + overrides)
# Staged checkpoint names (RIBONANZANET2_REACTIVITY_CHECKPOINTS) -> files: "alpha" is pytorch_model_fsdp.bin.
REQUIRED=(Network.py dropout.py pairwise.yaml pytorch_model_fsdp.bin)
missing=()
for staged in "${REQUIRED[@]}"; do
    [ -f "${WEIGHTS_DIR}/${staged}" ] || missing+=("$staged")
done

if [ "${#missing[@]}" -gt 0 ] && [ -n "${PROTO_RIBONANZANET2_WEIGHTS_DIR:-}" ]; then
    echo "ERROR: PROTO_RIBONANZANET2_WEIGHTS_DIR=${PROTO_RIBONANZANET2_WEIGHTS_DIR} is missing: ${missing[*]}" >&2
    echo "Point it at the unpacked Kaggle model shujun717/ribonanzanet2/PyTorch/alpha/1 (see SETUP.md)." >&2
    exit 1
elif [ "${#missing[@]}" -gt 0 ]; then
    {
        echo "[proto-tools] ASSET_NOT_AVAILABLE: ribonanzanet2:weights"
        echo "RibonanzaNet2 (${REQUIRED[*]}) is not staged in ${WEIGHTS_DIR}."
        echo "License / access: MIT, distributed only through Kaggle (a signed-in account is needed to download)."
        echo "Provisioning steps (see the toolkit's SETUP.md for copy-paste commands):"
        echo "  1. Download the Kaggle model shujun717/ribonanzanet2/PyTorch/alpha/1 and unpack it into ${WEIGHTS_DIR},"
        echo "     or set PROTO_RIBONANZANET2_WEIGHTS_DIR to the unpacked directory."
        echo "  2. For ribonanzanet2-secondary-structure, also put the five *.pt files of the Kaggle dataset"
        echo "     shujun717/rnet2-alpha-ss-weights in ${WEIGHTS_DIR}/ss/."
    } >&2
    exit 64
fi
echo "[ribonanzanet2] Using staged RibonanzaNet2 at ${WEIGHTS_DIR}"

# The wrapper was written against these files of model version alpha/1. Another version may still
# load, so a difference is only reported.
declare -A KNOWN_SHA256=(
    [Network.py]=64bd5d1f45e92d7d0dd3de6b1f6a12687b8f556457947d267dbc2095b03008e4
    [dropout.py]=127df4c2f78d54d51487a4f0b4cf90a791d80ab6a208b74276858f305e92aa4e
    [pairwise.yaml]=0d90ad2f69b5fa230b5da5546646a666c160cab28493c2f5c0677e1a058489ff
)
for staged in "${!KNOWN_SHA256[@]}"; do
    if [ "$(proto_sha256 "${WEIGHTS_DIR}/${staged}")" != "${KNOWN_SHA256[$staged]}" ]; then
        echo "WARNING: staged ${staged} differs from Kaggle model version alpha/1, which this wrapper was tested with." >&2
    fi
done
if ! compgen -G "${WEIGHTS_DIR}/ss/*.pt" > /dev/null; then
    echo "NOTE: no ${WEIGHTS_DIR}/ss/*.pt; ribonanzanet2-secondary-structure needs rnet2-alpha-ss-weights there." >&2
fi

proto_install_pytorch

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

echo "RibonanzaNet2 setup complete!"
