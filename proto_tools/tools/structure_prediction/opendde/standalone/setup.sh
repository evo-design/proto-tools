#!/bin/bash
# Setup script for the OpenDDE standalone environment.
#
# OpenDDE is an all-atom biomolecular structure-prediction model (Apache-2.0,
# https://github.com/aurekaresearch/OpenDDE). It ships as the `opendde` pip
# package; the `opendde[gpu]` extra adds cuequivariance + triton (Linux x86_64,
# CUDA 12.6). It requires Python 3.11-3.13 (we pin 3.12) and torch 2.7.1.
#
# Weights (checkpoints/v1/opendde.pt, checkpoints/v1/opendde_abag.pt) plus the
# runtime `common/` assets are pulled from HuggingFace (aurekaresearch/OpenDDE,
# public, Apache-2.0) at a pinned revision into the resolved OPENDDE_ROOT_DIR,
# which OpenDDE reads at runtime. Expected layout:
#   $OPENDDE_ROOT_DIR/checkpoint/opendde.pt
#   $OPENDDE_ROOT_DIR/checkpoint/opendde_abag.pt
#   $OPENDDE_ROOT_DIR/common/...
# (search_database/ is only needed for --use_template / --use_rna_msa, which are
#  off by default in the tool layer, so it is intentionally not downloaded here.)
set -euo pipefail
source standalone_helpers.sh

echo "Setting up OpenDDE standalone environment..."

# OpenDDE pins torch==2.7.1. Install it through the compute-matched proto index so
# the CUDA build matches the detected platform, pinning the exact version here so
# that `uv pip install -r requirements.txt` (which brings opendde[gpu]'s torch==2.7.1
# requirement) does not swap in a non-CUDA wheel. The [gpu] extra's cuequivariance /
# triton target CUDA 12.6; if the detected platform differs, override RECOMMENDED_*
# or adjust the pin.
OPENDDE_TORCH_SPEC=$(proto_torch_spec "torch==2.7.1")
OVERRIDE_ARGS=()
# Where the index serves no torch 2.7 (cu130), override opendde[gpu]'s own torch==2.7.1 too.
if [ "$OPENDDE_TORCH_SPEC" != "torch==2.7.1" ]; then
    OVERRIDE_ARGS=(--override "$(proto_uv_override_file "$OPENDDE_TORCH_SPEC")")
fi
proto_install_pytorch "$OPENDDE_TORCH_SPEC"

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"}

# ─── Weights + runtime assets ───────────────────────────────────────────────
# OpenDDE reads checkpoints and common assets from OPENDDE_ROOT_DIR. Resolve the
# managed weights directory and treat it as OPENDDE_ROOT_DIR (inference.py resolves
# the same path at runtime via resolve_weights_dir("opendde")).
proto_resolve_weights_dir opendde
CKPT_DIR="${WEIGHTS_DIR}/checkpoint"
mkdir -p "$CKPT_DIR"

HF_REPO="aurekaresearch/OpenDDE"
# Release revision that holds checkpoints/v1/ and common/; digests from upstream's docs/supported_models.md
HF_REVISION="e37b53cd1a703bb96a51daa48981126721768369"
HF_BASE="https://huggingface.co/${HF_REPO}/resolve/${HF_REVISION}"
OPENDDE_SHA256="7b826620390afad877ee2babc6a4d0df81b94d3a0be030959853d6a7da0807cc"
OPENDDE_ABAG_SHA256="5cf37441ddef2a2f148b81dd4a218ad274f996fecaf17dec901ab6cf1351713d"

# Checkpoints land at the paths OpenDDE loads by default; a file already there with the right digest is kept
echo "Downloading OpenDDE checkpoints..."
proto_download_verified "${HF_BASE}/checkpoints/v1/opendde.pt" "${CKPT_DIR}/opendde.pt" "$OPENDDE_SHA256"
proto_download_verified "${HF_BASE}/checkpoints/v1/opendde_abag.pt" "${CKPT_DIR}/opendde_abag.pt" "$OPENDDE_ABAG_SHA256"

# common/ assets via huggingface_hub, which is idempotent and resumable
echo "Downloading OpenDDE common assets..."
uv pip install "huggingface_hub"
python - <<PY
from huggingface_hub import snapshot_download

snapshot_download(
    "${HF_REPO}", revision="${HF_REVISION}", allow_patterns=["common/*", "common/**"], local_dir="${WEIGHTS_DIR}"
)
PY

echo "OpenDDE setup complete! (OPENDDE_ROOT_DIR=${WEIGHTS_DIR})"
