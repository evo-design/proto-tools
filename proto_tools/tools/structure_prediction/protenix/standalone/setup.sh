#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

echo "Setting up Protenix standalone environment..."

# Determine CUDA toolkit version to install for JIT compilation.
# DETECTED_CUDA_VERSION is injected by compute_deps.py (e.g., "12" or "13").
# Cap at 12.8 for CUDA 13+ since toolkit 13 is too new for PyTorch JIT.
DETECTED_CUDA_MAJOR="${DETECTED_CUDA_VERSION:-12}"
if [ "$DETECTED_CUDA_MAJOR" -ge 13 ] 2>/dev/null; then
    CUDA_TOOLKIT_VERSION="12.8"
    echo "Detected CUDA ${DETECTED_CUDA_MAJOR} — using CUDA toolkit ${CUDA_TOOLKIT_VERSION} for compatibility"
else
    CUDA_TOOLKIT_VERSION="${DETECTED_CUDA_MAJOR}.1"
    echo "Detected CUDA ${DETECTED_CUDA_MAJOR} — using CUDA toolkit ${CUDA_TOOLKIT_VERSION}"
fi

# cu130 has no torch 2.7.1: override to its first torch, swap cuequivariance ops for the CUDA 13
# build, use a CUDA 13 toolkit, and drop torchvision/torchaudio (unused, no aarch64 cu130 build).
OVERRIDE_ARGS=()
CU13_ARGS=()
if [[ "${RECOMMENDED_TORCH_INDEX:-}" == */cu130 ]]; then
    CUDA_TOOLKIT_VERSION="13.0"
    OVERRIDE_ARGS=(--override "$(proto_uv_override_file "$(proto_torch_spec "torch==2.7.1")" "triton==3.5.1" \
        'torchvision; sys_platform == "never"' 'torchaudio; sys_platform == "never"' \
        'cuequivariance-ops-torch-cu12; sys_platform == "never"')")
    CU13_ARGS=("cuequivariance-ops-torch-cu13==0.8.0")
    echo "cu130 index: overriding protenix's torch 2.7.1 stack to torch ${RECOMMENDED_TORCH_FLOOR:-} with CUDA toolkit 13.0"
fi

# The toolkit and gcc 12 compile protenix's CUDA extensions at setup and at run time.
# torch's wheels bring their own cudnn
proto_install_cuda_toolkit "$CUDA_TOOLKIT_VERSION" --no-cudnn "cuda-nvcc=${CUDA_TOOLKIT_VERSION}" "gcc=12.*" "gxx=12.*" "sysroot_linux-64=2.17"
proto_cuda_build_env

# Install protenix with CUDA-aware PyTorch wheels. unsafe-best-match is required
# because uv's default index strategy treats the PyTorch index as authoritative for
# common packages like tqdm that exist on both indices, causing resolution failures.
# The version floor (>=1.0.0) prevents silent fallback to the empty 0.0.1 placeholder.
echo "Installing protenix (platform: ${DETECTED_COMPUTE_PLATFORM:-unknown})..."
uv pip install -r requirements.txt ${CU13_ARGS[@]+"${CU13_ARGS[@]}"} ${OVERRIDE_ARGS[@]+"${OVERRIDE_ARGS[@]}"} \
    --extra-index-url "${RECOMMENDED_TORCH_INDEX}" \
    --index-strategy unsafe-best-match

# torch 2.6 pins triton 3.2.0, which breaks on conda-forge Python 3.12 (PY_SSIZE_T_CLEAN, and
# "libcuda.so not found"), so that triton alone is replaced, after every other install so uv cannot
# pull it back. Any other torch keeps the triton it pins: newer tritons build sm_90 kernels with a
# CUDA 13 ptxas that CUDA 12 drivers refuse ("device kernel image is invalid").
if python -c "import sys, triton; sys.exit(not triton.__version__.startswith('3.2.'))"; then
    echo "Replacing triton 3.2..."
    uv pip install "triton==3.3.1"
fi

# Locate site-packages for patching and sitecustomize.py
SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])")

# Patch protenix's torch_ext_compile.py to use the current GPU's architecture
# instead of hardcoded sm_70/sm_80. Protenix upstream overrides TORCH_CUDA_ARCH_LIST
# and hardcodes -gencode flags, so our env var alone is insufficient.
# TORCH_CUDA_ARCH_LIST is injected by compute_deps.py (e.g., "12.0").
COMPILE_PY="$SITE_PACKAGES/protenix/model/layer_norm/torch_ext_compile.py"
GPU_ARCH="${TORCH_CUDA_ARCH_LIST:-}"
if [ -f "$COMPILE_PY" ] && [ -n "$GPU_ARCH" ]; then
    GPU_SM="sm_${GPU_ARCH//./}"  # e.g., "12.0" -> "sm_120"
    GPU_COMPUTE="compute_${GPU_ARCH//./}"
    echo "Patching $COMPILE_PY for $GPU_SM (arch $GPU_ARCH)"
    # Replace the hardcoded TORCH_CUDA_ARCH_LIST
    sed -i "s|os.environ\[\"TORCH_CUDA_ARCH_LIST\"\] = .*|os.environ[\"TORCH_CUDA_ARCH_LIST\"] = \"$GPU_ARCH\"|" "$COMPILE_PY"
    # Replace hardcoded -gencode flags with the detected arch
    python -c "
import os, re

with open('$COMPILE_PY', 'r') as f:
    content = f.read()

# Replace all -gencode flag pairs with a single one for the detected arch
content = re.sub(
    r'(\"-gencode\",\s*\n\s*\"arch=compute_\d+,code=sm_\d+\",\s*\n\s*)+',
    '\"-gencode\",\n            \"arch=$GPU_COMPUTE,code=$GPU_SM\",\n            ',
    content,
)

# protenix 2.x picks its gencode flags from a _wanted table that stops at sm_100; add this GPU's arch
gpu = '${GPU_ARCH//./}'
if '_wanted = [' in content and f'(\"{gpu}\", \"{gpu}\")' not in content:
    content = content.replace('_wanted = [', f'_wanted = [\n        (\"{gpu}\", \"{gpu}\"),', 1)

# Write a new file and swap it in: uv hardlinks installed files across envs, so an in-place write
# would patch every env sharing this one
with open('$COMPILE_PY.proto-patch', 'w') as f:
    f.write(content)
os.replace('$COMPILE_PY.proto-patch', '$COMPILE_PY')
"
    echo "Patched torch_ext_compile.py for $GPU_SM"
fi

# Create a sitecustomize.py to set CUDA environment variables automatically when Python starts
# This ensures the environment is configured before any imports happen
cat > "$SITE_PACKAGES/sitecustomize.py" <<SITECUSTOMIZE
# Auto-generated CUDA environment setup for Protenix venv
import os

cuda_home = "$CUDA_HOME"
venv_bin = "$VENV_PATH/bin"
cuda_targets_include = "$CUDA_TARGETS_INCLUDE"

# Set CUDA environment variables
os.environ["CUDA_HOME"] = cuda_home
# Use conda-forge GCC 12 from cuda_env for runtime JIT compilation (nvcc compat)
os.environ["CC"] = cuda_home + "/bin/gcc"
os.environ["CXX"] = cuda_home + "/bin/g++"
os.environ["PATH"] = f"{venv_bin}:{cuda_home}/bin:" + os.environ.get("PATH", "")
os.environ["CPATH"] = cuda_home + "/include:" + cuda_targets_include + ":" + os.environ.get("CPATH", "")
os.environ["CXXFLAGS"] = os.environ.get("CXXFLAGS", "") + f" -I{cuda_home}/include -I{cuda_targets_include}"
os.environ["LDFLAGS"] = os.environ.get("LDFLAGS", "") + f" -L{cuda_home}/lib"
os.environ["LIBRARY_PATH"] = cuda_home + "/lib:" + os.environ.get("LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = cuda_home + "/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
SITECUSTOMIZE

proto_resolve_weights_dir protenix

# Upstream's runner fetches these four files mid-prediction with no digest check
# (runner.inference.download_inference_cache passes check_weight=False), and
# components.cif.rdkit_mol.pkl is unpickled when it loads. Provision them here instead, verified,
# at the exact paths configs_data.py derives from PROTENIX_ROOT_DIR, so the runner finds them
# already present and never fetches its own copy.
#
# These objects sit at unversioned paths, so upstream can replace them where they stand. A checksum
# mismatch here most likely means the snapshot was rotated rather than that a transfer was
# corrupted: confirm the new file upstream, then update the digest below.
PROTENIX_COMMON="https://protenix.tos-cn-beijing.volces.com/common"
PROTENIX_COMPONENTS_SHA256="bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5"
PROTENIX_RDKIT_MOL_SHA256="d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35"
PROTENIX_CLUSTERS_SHA256="1ab4af905e75b382eda8dec59917dc3608bee0729e36b9e71baf860bbe86850c"
PROTENIX_OBSOLETE_SHA256="a4f3f63ac5d7eebd78b07995cc669b9eccd6f5d8813c9492c9df02868893cf33"

if [ ! -f "${WEIGHTS_DIR}/.protenix-common-ready" ]; then
    proto_download_verified "${PROTENIX_COMMON}/components.cif" \
        "${WEIGHTS_DIR}/common/components.cif" "$PROTENIX_COMPONENTS_SHA256"
    proto_download_verified "${PROTENIX_COMMON}/components.cif.rdkit_mol.pkl" \
        "${WEIGHTS_DIR}/common/components.cif.rdkit_mol.pkl" "$PROTENIX_RDKIT_MOL_SHA256"
    proto_download_verified "${PROTENIX_COMMON}/clusters-by-entity-40.txt" \
        "${WEIGHTS_DIR}/common/clusters-by-entity-40.txt" "$PROTENIX_CLUSTERS_SHA256"
    proto_download_verified "${PROTENIX_COMMON}/obsolete_release_date.csv" \
        "${WEIGHTS_DIR}/common/obsolete_release_date.csv" "$PROTENIX_OBSOLETE_SHA256"
    python - "$WEIGHTS_DIR" <<'PROTENIX_COMMON_CHECK'
import sys
from pathlib import Path

root = Path(sys.argv[1])
for name in (
    "components.cif",
    "components.cif.rdkit_mol.pkl",
    "clusters-by-entity-40.txt",
    "obsolete_release_date.csv",
):
    if not (root / "common" / name).is_file():
        raise FileNotFoundError(f"Protenix reference data missing: {name}")
(root / ".protenix-common-ready").touch()
PROTENIX_COMMON_CHECK
fi

echo "Testing CUDA extension compilation..."
python -c "from protenix.model.layer_norm.layer_norm import FusedLayerNorm; print('✓ Protenix CUDA extensions loaded successfully')" || {
    echo "ERROR: protenix setup: layer_norm CUDA extension failed to load (FusedLayerNorm import)" >&2
    exit 1
}

echo "Protenix setup complete!"
