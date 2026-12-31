#!/bin/bash
# Setup script for AlphaFold3 standalone environment.
#
# Builds AlphaFold3 from source into a micromamba venv (CUDA toolkit + JAX +
# HMMER + zlib/zstd + AF3 clone + pip install + build_data). Works everywhere
# micromamba runs. The model parameters are downloaded up front from the URL
# DeepMind publishes them at.
#
# MSAs are supplied by the caller via the input JSON (proto_tools delegates
# MSA generation to mmseqs2-homology-search), so at runtime we pass
# --norun_data_pipeline and skip the ~630 GB sequence DBs.

set -euo pipefail
source standalone_helpers.sh

echo "Setting up AlphaFold3 standalone environment..."

# Download the model parameters (~1 GB) before the env build, so a network or
# disk failure surfaces in seconds rather than after a long build.
# Kept zstd-compressed because AF3's params loader reads *.bin.zst directly, so
# decompressing would only cost ~3 GB of disk. The weights license permits
# neither commercial use nor redistribution, hence the terms notice below.
proto_resolve_weights_dir alphafold3
AF3_WEIGHTS_URL="https://storage.googleapis.com/alphafold3/af3.bin.zst"
AF3_WEIGHTS_SHA256="74d0258616917cd122f5eab6d076afe4a8930e96823851e65e4f777dfb1f33ff"
if compgen -G "$WEIGHTS_DIR/*.bin*" >/dev/null; then
  echo "[af3] Model parameters already present in $WEIGHTS_DIR — skipping download"
else
  echo "[af3] Downloading AlphaFold3 model parameters (~1 GB) to $WEIGHTS_DIR ..."
  echo "[af3] Subject to DeepMind's AlphaFold 3 Model Parameters Terms of Use"
  echo "[af3] (non-commercial organizations only; redistribution prohibited):"
  echo "[af3]   https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md"
  # proto_download_verified stages under a dot-prefixed temp name and checks the
  # SHA-256 before moving it into place, so neither an interrupted transfer nor a
  # bad download can leave an af3.bin.zst that the *.bin* checks here and in
  # inference.py would both read as provisioned.
  if ! proto_download_verified "$AF3_WEIGHTS_URL" "${WEIGHTS_DIR}/af3.bin.zst" "$AF3_WEIGHTS_SHA256"; then
    echo "[af3] ERROR: failed to download AlphaFold3 parameters from $AF3_WEIGHTS_URL" >&2
    echo "[af3] Place af3.bin / af3.bin.zst in $WEIGHTS_DIR yourself, or point" >&2
    echo "[af3] PROTO_ALPHAFOLD3_WEIGHTS_DIR at an existing copy." >&2
    exit 1
  fi
  echo "[af3] Model parameters downloaded to ${WEIGHTS_DIR}/af3.bin.zst"
fi

AF3_VERSION="v3.0.2"

proto_install_cuda_toolkit "${ALPHAFOLD3_CUDA_TOOLKIT_CONSTRAINT:-}"

echo "Installing worker dependencies from requirements.txt..."
uv pip install -r requirements.txt

# AlphaFold3 v3.0.2 pins jax==0.9.1 and jax[cuda12]==0.9.1. Default to that pin
# unless the user overrides via ALPHAFOLD3_JAX_SPEC.
ALPHAFOLD3_JAX_SPEC="${ALPHAFOLD3_JAX_SPEC:-jax[cuda12]==0.9.1}"
export ALPHAFOLD3_JAX_SPEC
proto_install_jax ALPHAFOLD3

# AlphaFold3 runtime + build deps:
#   - hmmer: AF3 calls shutil.which() for jackhmmer/nhmmer/hmmalign/hmmsearch/hmmbuild
#     at startup regardless of --run_data_pipeline, so HMMER must be on PATH.
#   - zlib, zstd: required by AF3's cifpp C++ extension at build time (matches the
#     zlib1g-dev + zstd system deps in DeepMind's Dockerfile).
echo "Installing HMMER + zlib/zstd dev libs via micromamba..."
"$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -c bioconda -y hmmer zlib zstd

# Clone and install AlphaFold3 from source (not published to PyPI)
AF3_REPO_DIR="${VENV_PATH}/src/alphafold3"
if [ -d "$AF3_REPO_DIR" ]; then
  echo "Updating existing AlphaFold3 clone to $AF3_VERSION..."
  git -C "$AF3_REPO_DIR" fetch --tags --depth 1 origin "$AF3_VERSION"
  git -C "$AF3_REPO_DIR" checkout "$AF3_VERSION"
else
  echo "Cloning AlphaFold3 ($AF3_VERSION)..."
  mkdir -p "$(dirname "$AF3_REPO_DIR")"
  git clone --depth 1 --branch "$AF3_VERSION" \
    https://github.com/google-deepmind/alphafold3.git "$AF3_REPO_DIR"
fi

echo "Installing AlphaFold3 from local clone..."
# Resolve cifpp's zlib to the conda-installed copy in the tool env, standing in
# for the zlib1g-dev + zstd system deps DeepMind's Dockerfile installs.
# CMAKE_PREFIX_PATH lets find_package(ZLIB) locate it on hosts without system
# zlib headers; the compiler paths cover the #include <zlib.h> in its compile.
export CMAKE_PREFIX_PATH="$VENV_PATH${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export CPLUS_INCLUDE_PATH="$VENV_PATH/include:${CPLUS_INCLUDE_PATH:-}"
export C_INCLUDE_PATH="$VENV_PATH/include:${C_INCLUDE_PATH:-}"
export LIBRARY_PATH="$VENV_PATH/lib:${LIBRARY_PATH:-}"
# cifpp's CMake downloads the CCD through CMake's own curl, which trusts only the host CA bundle,
# and a bundle older than files.wwpdb.org's root fails the build. Trust the first host bundle
# found (keeps any site CA) plus certifi's current one (covers roots the host lacks).
uv pip install certifi
AF3_CA_BUNDLE="$VENV_PATH/af3-build-ca-bundle.pem"
{
  for ca in "${SSL_CERT_FILE:-}" /etc/ssl/certs/ca-certificates.crt \
      /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem; do
    if [ -n "$ca" ] && [ -f "$ca" ]; then cat "$ca"; break; fi
  done
  cat "$("$VENV_PATH/bin/python" -c 'import certifi; print(certifi.where())')"
} > "$AF3_CA_BUNDLE"
# CMake 4.x (bundled by uv's build isolation) rejects sub-projects declaring
# cmake_minimum_required(VERSION < 3.5). The forward-compat shim restores the
# old policy defaults for AF3's FetchContent'd deps (cifpp, pybind11, catch2).
SSL_CERT_FILE="$AF3_CA_BUNDLE" CMAKE_POLICY_VERSION_MINIMUM=3.5 uv pip install "$AF3_REPO_DIR"

# AF3's install may pull a jax/jaxlib that conflicts with our CUDA plugin; re-apply pin
echo "Re-applying JAX spec after AlphaFold3 install..."
uv pip install --upgrade "$ALPHAFOLD3_JAX_SPEC"

# Build the chemical-components data file (AF3 Dockerfile runs this post-install).
# `build_data` is registered as a console-script entry point in AF3's pyproject.toml.
echo "Building AlphaFold3 chemical components database..."
build_data

# Record the repo path so inference.py can locate run_alphafold.py at runtime
echo "$AF3_REPO_DIR" > "$VENV_PATH/alphafold3_repo_path.txt"

echo "AlphaFold3 setup complete!"
