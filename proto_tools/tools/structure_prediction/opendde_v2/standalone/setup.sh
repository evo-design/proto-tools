#!/bin/bash
# Setup script for the OpenDDE-v2 standalone environment.
#
# OpenDDE is an all-atom biomolecular structure-prediction model
# (https://github.com/aurekaresearch/OpenDDE; code Apache-2.0). Release 2.0.0 adds the
# opendde_v2 architecture and requires Python 3.12-3.14 (pinned to 3.12) and torch >= 2.12.
#
# The v2 weights (checkpoints/v2/opendde_v2.pt, checkpoints/v2/opendde_v2_co.pt, under the
# OpenDDE-v2 Community License) plus the runtime `common/` assets are pulled from
# HuggingFace (aurekaresearch/OpenDDE, public) at a pinned revision into the resolved
# OPENDDE_ROOT_DIR, which OpenDDE reads at runtime. Expected layout:
#   $OPENDDE_ROOT_DIR/checkpoint/opendde_v2.pt
#   $OPENDDE_ROOT_DIR/checkpoint/opendde_v2_co.pt
#   $OPENDDE_ROOT_DIR/common/...
# (search_database/ serves OpenDDE's template and RNA MSA pipelines, which the tool does not
#  expose, so it is not downloaded.)
set -euo pipefail
source standalone_helpers.sh

echo "Setting up OpenDDE-v2 standalone environment..."

# torch >= 2.12 wheels exist only on CUDA 12+ indices, which need driver >= 525
if [ "${DETECTED_COMPUTE_PLATFORM:-cpu}" = "cuda" ] && [ "${DETECTED_DRIVER_VERSION:-0}" -lt 525 ]; then
    echo "OpenDDE-v2 needs torch>=2.12, which requires NVIDIA driver >= 525 (CUDA 12+)." >&2
    echo "Detected driver major version: ${DETECTED_DRIVER_VERSION:-unknown}" >&2
    exit 1
fi
# torch >= 2.12 has no cu128 build; cu126 wheels run on every CUDA 12+ driver and match the cuEquivariance CUDA 12 kernels
if [[ "${RECOMMENDED_TORCH_INDEX:-}" == */cu128 ]]; then
    RECOMMENDED_TORCH_INDEX="${RECOMMENDED_TORCH_INDEX%/cu128}/cu126"
fi

# Pin torch through the compute-matched proto index so `uv pip install -r requirements.txt`
# (opendde needs torch>=2.12,<2.16) keeps this build.
proto_install_pytorch "torch==2.12.1"

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

# ─── Weights + runtime assets ───────────────────────────────────────────────
# OpenDDE reads checkpoints and common assets from OPENDDE_ROOT_DIR; inference.py resolves the
# same managed weights directory at runtime via resolve_weights_dir("opendde_v2").
proto_resolve_weights_dir opendde_v2
CKPT_DIR="${WEIGHTS_DIR}/checkpoint"
mkdir -p "$CKPT_DIR"

HF_REPO="aurekaresearch/OpenDDE"
# Release revision that holds checkpoints/v2/ and common/; digests from upstream's docs/supported_models.md
HF_REVISION="e37b53cd1a703bb96a51daa48981126721768369"
HF_BASE="https://huggingface.co/${HF_REPO}/resolve/${HF_REVISION}"
OPENDDE_V2_SHA256="7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492"
OPENDDE_V2_CO_SHA256="230f9e30e3075ab31d8ccc8fabc27042b78f82d4c58202d435ddd5681c82c27d"

# Checkpoints land at the paths OpenDDE loads from; a file already there with the right digest is kept
echo "Downloading OpenDDE-v2 checkpoints..."
proto_download_verified "${HF_BASE}/checkpoints/v2/opendde_v2.pt" "${CKPT_DIR}/opendde_v2.pt" "$OPENDDE_V2_SHA256"
proto_download_verified "${HF_BASE}/checkpoints/v2/opendde_v2_co.pt" "${CKPT_DIR}/opendde_v2_co.pt" "$OPENDDE_V2_CO_SHA256"

# common/ assets via huggingface_hub, which is idempotent and resumable
echo "Downloading OpenDDE common assets..."
uv pip install "huggingface_hub"
python - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    "${HF_REPO}", revision="${HF_REVISION}", allow_patterns=["common/*", "common/**"], local_dir="${WEIGHTS_DIR}"
)
PY

echo "OpenDDE-v2 setup complete! (OPENDDE_ROOT_DIR=${WEIGHTS_DIR})"
