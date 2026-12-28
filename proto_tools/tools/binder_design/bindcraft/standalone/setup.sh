#!/bin/bash
# Provisioning script for the BindCraft standalone env.
set -euo pipefail
source standalone_helpers.sh

echo "BindCraft license notices:"
echo "  BindCraft — MIT (https://github.com/martinpacesa/BindCraft)"
echo "  PyRosetta — non-commercial / academic only (https://www.rosettacommons.org/software/license-and-download)"
echo "  AlphaFold2 weights — CC BY 4.0 (https://github.com/google-deepmind/alphafold)"

proto_install_cuda_toolkit "${BINDCRAFT_CUDA_TOOLKIT_CONSTRAINT:-}"

export BINDCRAFT_JAX_SPEC="${BINDCRAFT_JAX_SPEC:-jax[cuda12]==0.5.3}"
proto_install_jax BINDCRAFT

echo "Installing pinned Python dependencies..."
uv pip install -r requirements.txt

echo "Installing ColabDesign (pinned, --no-deps)..."
uv pip install --no-deps "colabdesign @ git+https://github.com/sokrypton/ColabDesign.git@e31a56fe1d9b4de25c8697f3a28b75892941cc72"

# Pinned like BindCraft and ColabDesign above: newer PyRosetta builds take a
# core.pose.DockingPartners for InterfaceAnalyzerMover.set_interface(), while the pinned
# BindCraft passes the string form ("A_B") its functions/pyrosetta_utils.py has always used.
# 2024.42 is contemporaneous with BindCraft v1.2.0 and accepts that string.
# linux-aarch64's newest build, 2023.11, accepts it too.
BINDCRAFT_PYROSETTA_DEFAULT=2024.42
[ "$(uname -m)" = "aarch64" ] && BINDCRAFT_PYROSETTA_DEFAULT=2023.11
echo "Installing PyRosetta via conda channel..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" \
    -c https://conda.rosettacommons.org \
    -c conda-forge \
    "pyrosetta=${BINDCRAFT_PYROSETTA_VERSION:-$BINDCRAFT_PYROSETTA_DEFAULT}"

# AF2 weights are shared with the alphafold2 toolkit (~5.3 GB, downloaded once).
proto_ensure_af2_params

# BindCraft is not a Python package — clone the repo so bindcraft.py + functions/ are on disk.
BINDCRAFT_COMMIT="7cd4ace1b7407adf66a50dfefa47de2270f5e4a9"
BINDCRAFT_DIR="${TOOL_VENV_PATH:-$VIRTUAL_ENV}/data/BindCraft"
if [ ! -d "$BINDCRAFT_DIR/.git" ]; then
    echo "Cloning BindCraft repository..."
    mkdir -p "$(dirname "$BINDCRAFT_DIR")"
    git clone https://github.com/martinpacesa/BindCraft.git "$BINDCRAFT_DIR"
fi
git -C "$BINDCRAFT_DIR" fetch origin
git -C "$BINDCRAFT_DIR" checkout "$BINDCRAFT_COMMIT"
echo "BindCraft pinned to ${BINDCRAFT_COMMIT}"

chmod +x "$BINDCRAFT_DIR/functions/dssp" "$BINDCRAFT_DIR/functions/DAlphaBall.gcc"

# The bundled dssp and DAlphaBall are x86_64-only; build both on aarch64 (BUNS filtering needs DAlphaBall).
if [ "$(uname -m)" = "aarch64" ]; then
    proto_install_mkdssp "$BINDCRAFT_DIR/functions/dssp"
    proto_build_dalphaball "$BINDCRAFT_DIR/functions/DAlphaBall.gcc"
fi

# Wrap DAlphaBall.gcc (run by Rosetta for the BUNS surf_vol calc) so it finds libgfortran.so.5 in
# the conda env lib/ — scoped to this helper, since LD_LIBRARY_PATH is stripped for JAX/CUDA tools.
# Idempotent: only wraps a real ELF.
DAB="$BINDCRAFT_DIR/functions/DAlphaBall.gcc"
if [ -f "$DAB" ] && head -c4 "$DAB" | grep -q "ELF"; then
    mv -f "$DAB" "$BINDCRAFT_DIR/functions/DAlphaBall.real"
    cat > "$DAB" <<'SHIM'
#!/bin/sh
# proto-tools: resolve libgfortran from the conda env lib/ for this helper only.
here="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export LD_LIBRARY_PATH="$here/../../../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$here/DAlphaBall.real" "$@"
SHIM
    chmod +x "$DAB"
    echo "Wrapped DAlphaBall.gcc to resolve libgfortran from the conda env lib/."
fi

echo "BindCraft setup complete!"
