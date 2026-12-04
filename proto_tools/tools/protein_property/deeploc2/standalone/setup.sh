#!/bin/bash
# Setup script for the DeepLoc 2.1 standalone environment.
#
# DeepLoc 2.1 is user-provisioned: DTU distributes it under an academic license that requires
# per-user registration, so it is NOT auto-downloaded. The license also forbids redistribution,
# so the package is never vendored into this repository or baked into an image.
#
# Extract the DTU archive once and set DEEPLOC2_HOME (or PROTO_DEEPLOC2_WEIGHTS_DIR) to the
# resulting deeploc2_package directory, or copy that directory's contents into
# PROTO_MODEL_CACHE/deeploc2/weights. See the toolkit's SETUP.md.
#
# The embedding backbones are not part of the DTU package. ESM-1b (Fast) is fetched by fair-esm
# into TORCH_HOME and ProtT5-XL-UniRef50 (Accurate) by transformers into HF_HOME on first use;
# the worker points both at this toolkit's cache.
set -euo pipefail
source standalone_helpers.sh

MARKERS=("setup.py" "DeepLoc2/deeploc2.py" "DeepLoc2/model.py")
MODEL_FILE="DeepLoc2/models/models_esm1b/0_1Layer.ckpt"

# ─── Fail-fast install precheck ─────────────────────────────────────────────
# Search DEEPLOC2_HOME, then the managed weights cache (proto_resolve_weights_dir honors
# PROTO_DEEPLOC2_WEIGHTS_DIR and PROTO_MODEL_CACHE). A path set by hand that holds no package is
# an error (exit 1); nothing configured emits the skip sentinel (exit 64) so env builds and tests
# skip cleanly on un-provisioned hosts. The archive's top-level directory is accepted as well.
proto_resolve_weights_dir deeploc2   # sets $WEIGHTS_DIR
if [ -n "${DEEPLOC2_HOME:-}" ]; then
    PACKAGE_ROOT="$DEEPLOC2_HOME"
    SOURCE="DEEPLOC2_HOME"
else
    PACKAGE_ROOT="$WEIGHTS_DIR"
    SOURCE="PROTO_DEEPLOC2_WEIGHTS_DIR / PROTO_MODEL_CACHE/deeploc2/weights"
fi
[ -f "${PACKAGE_ROOT}/deeploc2_package/setup.py" ] && PACKAGE_ROOT="${PACKAGE_ROOT}/deeploc2_package"

is_package_root() {
    local root="$1" marker
    for marker in "${MARKERS[@]}"; do
        [ -f "${root}/${marker}" ] || return 1
    done
}

if is_package_root "$PACKAGE_ROOT"; then
    if [ ! -f "${PACKAGE_ROOT}/${MODEL_FILE}" ]; then
        echo "ERROR: the DeepLoc 2.1 package at ${PACKAGE_ROOT} (${SOURCE}) has no classifier weights." >&2
        echo "Expected ${MODEL_FILE}. Re-extract the DTU archive; it ships them under DeepLoc2/models/." >&2
        exit 1
    fi
    echo "[deeploc2] Using DeepLoc 2.1 package at ${PACKAGE_ROOT}"
elif [ -n "${DEEPLOC2_HOME:-}" ] || [ -n "${PROTO_DEEPLOC2_WEIGHTS_DIR:-}" ]; then
    echo "ERROR: ${SOURCE} is set but ${PACKAGE_ROOT} is not a DeepLoc 2.1 package root." >&2
    echo "Point it at the extracted deeploc2_package directory, which holds ${MARKERS[*]}." >&2
    exit 1
else
    {
        echo "[proto-tools] ASSET_NOT_AVAILABLE: deeploc2:package"
        echo "DeepLoc 2.1 is not provisioned; it is required by deeploc2-predict."
        echo "License / access: DTU academic license, free for publicly funded academic, education and"
        echo "research institutions, gated behind per-user registration. Commercial use requires a"
        echo "separate license from health-software@dtu.dk."
        echo "Provisioning steps (see the toolkit's SETUP.md for copy-paste commands):"
        echo "  1. Request the package at https://services.healthtech.dtu.dk/services/DeepLoc-2.1/"
        echo "     (Downloads tab). A download link is e-mailed to you once approved."
        echo "  2. Extract deeploc-2.1.All.tar.gz; it holds a deeploc2_package directory with the"
        echo "     classifier weights."
        echo "  3. Copy that directory's contents into ${WEIGHTS_DIR} (no environment variable"
        echo "     needed), or set DEEPLOC2_HOME to the deeploc2_package directory."
    } >&2
    exit 64
fi

# torch 2.5.1 is the version the package was verified against (the reference image's base). It
# predates torch 2.6's weights_only default, which the classifier checkpoints and fair-esm's ESM-1b
# load cannot satisfy. The CUDA index for the host may not carry 2.5.1, so PyPI's build is allowed too.
proto_install_pytorch "torch==2.5.1" --index-strategy unsafe-best-match

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

# Install from a scratch copy so the build never writes build/ or egg-info into the user's copy.
# Without build isolation, setup.py's setup_requires are already satisfied by the env, and no
# PEP 517 wheel build runs its post-install hook (an ESM-1b download), which the worker does lazily.
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT
cp "$PACKAGE_ROOT/setup.py" "$PACKAGE_ROOT/README.md" "$BUILD_DIR/"
mkdir -p "$BUILD_DIR/DeepLoc2"
cp "$PACKAGE_ROOT"/DeepLoc2/*.py "$BUILD_DIR/DeepLoc2/"
cp -r "$PACKAGE_ROOT/DeepLoc2/models" "$BUILD_DIR/DeepLoc2/"
echo "Installing the staged DeepLoc 2.1 package..."
uv pip install --no-deps --no-build-isolation "$BUILD_DIR"

echo "DeepLoc 2.1 setup complete!"
