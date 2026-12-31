#!/bin/bash
# Setup script for BioEmu standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up BioEmu standalone environment..."

proto_install_cuda_toolkit "${BIOEMU_CUDA_TOOLKIT_CONSTRAINT:-}"
proto_install_pytorch

echo "Installing remaining dependencies..."
# tensorflow-cpu has no aarch64 wheel; drop it there so requirements.txt's tensorflow provides the module.
if [ "$(uname -m)" = "aarch64" ]; then
    uv pip install -r requirements.txt --override "$(proto_uv_override_file 'tensorflow-cpu; sys_platform == "never"')"
else
    uv pip install -r requirements.txt
fi

# Upgrade JAX to GPU-enabled build with driver-compatible CUDA libs.
# bioemu pins the CPU-only jax==0.4.35 package. Evoformer needs CUDA support.
# Hardcoded instead of proto_install_jax because bioemu requires exactly
# jax==0.4.35, and cuda12 is the only GPU extra at that version.
JAX_SPECS=("jax[cuda12]==0.4.35")
# Before jax 0.6, XLA aborts on newer GPUs ("Unsupported rounding mode for conversion"). 0.6.2 is the
# newest jax that takes numpy 1.26, and needs dm-haiku 0.0.17.
if [ "$(uname -m)" = "aarch64" ]; then
    JAX_SPECS=("jax[cuda12]==0.6.2" "dm-haiku==0.0.17")
fi
echo "Installing JAX with CUDA support: ${JAX_SPECS[*]}"
uv pip install --force-reinstall "${JAX_SPECS[@]}" "numpy==1.26.4"
if [ "$(uname -m)" = "aarch64" ]; then
    # jax 0.6 removed jax.tree_map, which bioemu's vendored AlphaFold still calls.
    SITE_PACKAGES=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    sed -i 's/\bjax\.tree_map(/jax.tree_util.tree_map(/g' "$SITE_PACKAGES"/_vendor/alphafold/model/*.py
    if grep -rq 'jax\.tree_map(' "$SITE_PACKAGES/_vendor/alphafold"; then
        echo "ERROR: bioemu setup: jax.tree_map calls remain in the vendored AlphaFold" >&2
        exit 1
    fi
fi

# AF2 params for the Evoformer embeddings, shared with the alphafold2 toolkit (~5.3 GB, downloaded
# once). bioemu's own downloader skips a folder holding download_finished.txt, so mark it as done.
proto_ensure_af2_params
touch "${AF2_PARAMS_DIR}/download_finished.txt"

echo "BioEmu setup complete!"
