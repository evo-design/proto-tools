#!/bin/bash
# Setup script for AlphaGenome standalone environment
set -euo pipefail
source standalone_helpers.sh

proto_check_gated_hf_repo "google/alphagenome-all-folds" "https://huggingface.co/google/alphagenome-all-folds"

echo "Setting up AlphaGenome standalone environment..."

# Resolve CUDA constraint (backward compat with ALPHAGENOME_CUDA_TOOLKIT_VERSION)
CUDA_CONSTRAINT="${ALPHAGENOME_CUDA_TOOLKIT_CONSTRAINT:-${ALPHAGENOME_CUDA_TOOLKIT_VERSION:-}}"
proto_install_cuda_toolkit "$CUDA_CONSTRAINT"

# Use one CUDNN installation by deleting the copy shipped by the mamba
# cuda-toolkit so JAX's pip-bundled nvidia-cudnn-cu12 (under
# site-packages/nvidia/cudnn/lib) is the only CUDNN visible at runtime.
# Without this, LD_LIBRARY_PATH=${VENV_PATH}/cuda_env/lib (env_vars.txt)
# exposes the toolkit's CUDNN first and mixes sublibs across versions
# → CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED. XLA only needs nvcc/ptxas
# from the toolkit, not its CUDNN.
rm -f "${VENV_PATH}/cuda_env/lib/libcudnn"*

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

# jax 0.12.2's CUDA plugin aborts on its first GPU call; bump only after the GPU tests pass.
ALPHAGENOME_JAX_VERSION="0.12.1"
if [ -n "${RECOMMENDED_JAX_VARIANT:-}" ]; then
  ALPHAGENOME_JAX_SPEC="${ALPHAGENOME_JAX_SPEC:-jax[${RECOMMENDED_JAX_VARIANT}]==${ALPHAGENOME_JAX_VERSION}}"
else
  ALPHAGENOME_JAX_SPEC="${ALPHAGENOME_JAX_SPEC:-jax==${ALPHAGENOME_JAX_VERSION}}"
fi
export ALPHAGENOME_JAX_SPEC
JAX_SPEC="${ALPHAGENOME_JAX_SPEC}"
proto_install_jax ALPHAGENOME

REPO_DIR="${VENV_PATH}/src/alphagenome_research"
ALPHAGENOME_COMMIT="b2046c6ae00a7e6d60fec071d6e4d19454a71f8e"
if [ ! -d "$REPO_DIR/.git" ]; then
  echo "Cloning alphagenome_research..."
  git clone https://github.com/google-deepmind/alphagenome_research.git "$REPO_DIR"
else
  echo "alphagenome_research already cloned."
fi
echo "Checking out pinned alphagenome_research commit ${ALPHAGENOME_COMMIT}..."
git -C "$REPO_DIR" fetch origin "$ALPHAGENOME_COMMIT"
git -C "$REPO_DIR" checkout "$ALPHAGENOME_COMMIT"
if [ "$(uname -m)" = "aarch64" ]; then
  # pybigwig (an alphagenome_research dependency) has no aarch64 wheel; its source build needs libcurl headers.
  "$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -y libcurl
  export CPATH="$VENV_PATH/include${CPATH:+:$CPATH}"
  export LIBRARY_PATH="$VENV_PATH/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
echo "Installing alphagenome_research from local clone..."
# alphagenome_research declares a bare ``alphagenome``. alphagenome 2.0.0 (2026-11-11) removed
# ``alphagenome.models.interval_scorers``, which inference.py imports, so keep the 0.x client.
uv pip install "$REPO_DIR" "alphagenome<2"

# alphagenome_research leaves JAX unconstrained and may upgrade jax/jaxlib to
# versions incompatible with the selected CUDA plugin. Re-apply the selected
# JAX spec to keep GPU wheels aligned with host driver/CUDA.
echo "Re-applying JAX compatibility spec after alphagenome_research install..."
# --upgrade also floats JAX's dependencies, so requirements.txt's caps constrain this step. A
# --constraint flag would make uv ignore UV_CONSTRAINT and drop the framework's caps, so append.
UV_CONSTRAINT="${UV_CONSTRAINT:-} requirements.txt" uv pip install --upgrade "${JAX_SPEC}"

SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])")
rm -f "$SITE_PACKAGES/sitecustomize.py"

echo "AlphaGenome setup complete!"
