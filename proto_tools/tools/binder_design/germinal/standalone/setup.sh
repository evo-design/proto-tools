#!/bin/bash
# Provisioning script for the Germinal antibody-design standalone env.
set -euo pipefail
source standalone_helpers.sh

echo "Germinal license notices:"
echo "  PyRosetta — non-commercial / academic only (https://www.rosettacommons.org/software/license-and-download)"
echo "  IgLM — non-commercial academic only (https://github.com/Graylab/IgLM)"

# cu130 has no torch 2.6, so use its first torch and CUDA 13. Skip torchvision/torchaudio: unused,
# and no aarch64 cu130 build.
if [[ "${RECOMMENDED_TORCH_INDEX:-}" == */cu130 ]]; then
    proto_install_cuda_toolkit "${GERMINAL_CUDA_TOOLKIT_CONSTRAINT:-13.0}"
    export GERMINAL_TORCH_SPEC="${GERMINAL_TORCH_SPEC:-$(proto_torch_spec "torch==2.6.*")}"
    proto_install_pytorch "$GERMINAL_TORCH_SPEC"
else
    proto_install_cuda_toolkit "${GERMINAL_CUDA_TOOLKIT_CONSTRAINT:-12.4.*}"
    export GERMINAL_TORCH_SPEC="${GERMINAL_TORCH_SPEC:-torch==2.6.*}"
    # torch 2.6's cudnn pin is only on PyPI now, hence unsafe-best-match. Pin torchaudio so it can't
    # float to another torch's build.
    proto_install_pytorch "$GERMINAL_TORCH_SPEC" torchvision "torchaudio==2.6.*" --index-strategy unsafe-best-match
fi
export GERMINAL_JAX_SPEC="${GERMINAL_JAX_SPEC:-jax[cuda12]==0.5.3}"
proto_install_jax GERMINAL

GERMINAL_DIR="${VENV_PATH}/data/germinal"
GERMINAL_COMMIT="${GERMINAL_COMMIT:-1e1c1a5b79884ae45abae030c9df90d9423a990a}"
mkdir -p "${VENV_PATH}/data"
if [ ! -d "$GERMINAL_DIR/.git" ]; then
    echo "Cloning SantiagoMille/germinal..."
    git clone https://github.com/SantiagoMille/germinal.git "$GERMINAL_DIR"
fi
git -C "$GERMINAL_DIR" fetch --depth=200 origin
git -C "$GERMINAL_DIR" checkout "$GERMINAL_COMMIT"
echo "Germinal pinned to ${GERMINAL_COMMIT}"

# JAX 0.5+ compat: convert grad_merge_method's string default to a bool dict.
sed -i \
    "s/\"grad_merge_method\": 'pcgrad'/\"grad_merge_method\": {\"scale\": False, \"mgda\": False, \"pcgrad\": True}/" \
    "$GERMINAL_DIR/colabdesign/colabdesign/af/model.py" || true
grep -q '"grad_merge_method": {"scale"' "$GERMINAL_DIR/colabdesign/colabdesign/af/model.py" \
    || { echo "ERROR: grad_merge_method sed patch did not apply to ${GERMINAL_DIR}"; exit 1; }

echo "Installing ColabDesign fork + Germinal (editable)..."
uv pip install -e "$GERMINAL_DIR/colabdesign"
uv pip install -e "$GERMINAL_DIR"

# colabfold (--no-deps): germinal/filters/af3.py imports run_mmseqs2 at module
# scope, and filter_utils.py imports af3 unconditionally for every backend.
echo "Installing colabfold (--no-deps)..."
uv pip install --no-deps colabfold==1.6.1

# Pinned like the Germinal commit above: PyRosetta builds from 2026.26 onward take a
# core.pose.DockingPartners for InterfaceAnalyzerMover.set_interface(), while the pinned
# Germinal passes the string form ("A_B") in germinal/filters/pyrosetta_utils.py.
# 2026.19 is contemporaneous with the pinned commit and accepts that string.
# linux-aarch64's newest build, 2023.11, accepts it too.
GERMINAL_PYROSETTA_DEFAULT=2026.19
[ "$(uname -m)" = "aarch64" ] && GERMINAL_PYROSETTA_DEFAULT=2023.11
echo "Installing PyRosetta via conda channel..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" \
    -c https://conda.rosettacommons.org \
    -c conda-forge \
    "pyrosetta=${GERMINAL_PYROSETTA_VERSION:-$GERMINAL_PYROSETTA_DEFAULT}"

# Chai-1 (default validation backend). chai-lab caps torch<2.7; on cu130, override it to keep the torch above.
echo "Installing Chai-1..."
if [[ "${RECOMMENDED_TORCH_INDEX:-}" == */cu130 ]]; then
    uv pip install "chai-lab==0.6.1" --override "$(proto_uv_override_file "$GERMINAL_TORCH_SPEC")"
else
    uv pip install "chai-lab==0.6.1"
fi
# Same pinned weights as the chai1 toolkit, in its folder (inference.py sets CHAI_DOWNLOADS_DIR)
proto_ensure_chai1_weights

echo "Installing antibody language models (--no-deps; would otherwise downgrade torch/jax)..."
# Pinned to the ablang toolkit's version: germinal reads that toolkit's cached AbLang2 weights.
uv pip install --no-deps "ablang2==0.2.1"
uv pip install --no-deps iglm
uv pip install rotary_embedding_torch

# colabdesign pulls iglm, whose unpinned transformers resolves to 5.x — broken under
# our torch 2.6 pin (refs torch.float8_e8m0fnu, torch>=2.7). Pin to 4.x.
uv pip install "transformers==4.46.*"

echo "Installing pinned Python dependencies..."
uv pip install -r requirements.txt

# AF-Multimer params, shared with the alphafold2 toolkit (~5.3 GB, downloaded once).
proto_ensure_af2_params

# Resolved after the AF2 helper, which points WEIGHTS_DIR at alphafold2's directory
proto_resolve_weights_dir germinal
mkdir -p "$WEIGHTS_DIR/binaries"

# DSSP from conda-forge (salilab is dead + linked an unavailable boost 1.73). Symlink in place —
# copying to $WEIGHTS_DIR breaks RPATH — and always reinstall so its libs stay in the env.
# Every py310 dssp 4.6.1 build links libmcfp 2.x and its mkdssp needs a symbol no libmcfp release has;
# the 4.6.0 _0 build predates that dependency and loads cleanly.
mkdir -p "$GERMINAL_DIR/params"
if [ "$(uname -m)" = "aarch64" ]; then
    # Own prefix: PyRosetta 2023.11 pins zlib 1.2.13, dssp needs >=1.3.2.
    proto_install_mkdssp "$GERMINAL_DIR/params/dssp"
else
    "$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge "dssp=4.6.0=*_0"
    ln -sf "$VENV_PATH/bin/mkdssp" "$GERMINAL_DIR/params/dssp"
    # Fail the build here rather than mid-design if mkdssp cannot load its libraries.
    "$GERMINAL_DIR/params/dssp" --version >/dev/null
fi

# DAlphaBall (buried-unsat-hbond computation). Germinal runs params/DAlphaBall.gcc from its own folder.
# Its bundled binary is x86_64, so aarch64 builds one into the env (required); elsewhere a cached
# source build is optional.
if [ "$(uname -m)" = "aarch64" ]; then
    proto_build_dalphaball "$GERMINAL_DIR/params/DAlphaBall.gcc"
else
    if [ ! -f "$WEIGHTS_DIR/binaries/DAlphaBall.gcc" ]; then
        (
            set +e
            "$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge gfortran gmp 2>/dev/null
            DALPHABALL_DIR=$(mktemp -d)
            git clone --depth 1 https://github.com/outpace-bio/DAlphaBall.git "$DALPHABALL_DIR" 2>&1
            cd "$DALPHABALL_DIR/src" && make 2>&1
            if [ -f DAlphaBall.gcc ]; then
                cp DAlphaBall.gcc "$WEIGHTS_DIR/binaries/DAlphaBall.gcc"
                chmod +x "$WEIGHTS_DIR/binaries/DAlphaBall.gcc"
            else
                echo "WARNING: DAlphaBall compilation failed; delta_unsat_hbonds will be unavailable."
            fi
            rm -rf "$DALPHABALL_DIR"
        ) || echo "WARNING: DAlphaBall build pipeline failed; continuing without it."
    fi
    [ -f "$WEIGHTS_DIR/binaries/DAlphaBall.gcc" ] && \
        ln -sf "$WEIGHTS_DIR/binaries/DAlphaBall.gcc" "$GERMINAL_DIR/params/DAlphaBall.gcc"
fi

# Smoke-test the Germinal package imports cleanly
python -c "
import sys
sys.path.insert(0, '$GERMINAL_DIR')
from germinal.utils import config as _gconfig
from germinal.utils import io as _gio
from germinal.design import design as _gdesign
print('Germinal imports OK')
"
echo "Germinal setup complete!"
