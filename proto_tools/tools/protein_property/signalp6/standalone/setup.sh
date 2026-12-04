#!/bin/bash
# Setup script for the SignalP 6.0 standalone environment.
#
# SignalP 6.0 is user-provisioned: DTU distributes it under an academic license that requires
# per-user registration, so it is NOT auto-downloaded. The license also forbids redistribution,
# so the package is never vendored into this repository or baked into an image.
#
# Extract the DTU archive once and set SIGNALP6_HOME (or PROTO_SIGNALP6_WEIGHTS_DIR) to the
# resulting signalp-6-package directory, or copy that directory's contents into
# PROTO_MODEL_CACHE/signalp6/weights. See the toolkit's SETUP.md.
set -euo pipefail
source standalone_helpers.sh

MARKERS=("setup.py" "signalp/predict.py")
MODEL_FILES=("models/distilled_model_signalp6.pt" "models/ensemble_model_signalp6.pt"
    "models/sequential_models_signalp6" "signalp/model_weights/distilled_model_signalp6.pt"
    "signalp/model_weights/ensemble_model_signalp6.pt" "signalp/model_weights/sequential_models_signalp6")

is_package_root() {
    local root="$1" marker
    for marker in "${MARKERS[@]}"; do
        [ -f "${root}/${marker}" ] || return 1
    done
}

has_model() {
    local root="$1" model
    for model in "${MODEL_FILES[@]}"; do
        [ -e "${root}/${model}" ] && return 0
    done
    return 1
}

# ─── Fail-fast install precheck ─────────────────────────────────────────────
# Search the same locations the worker resolves: SIGNALP6_HOME, then the managed weights cache
# (proto_resolve_weights_dir honors PROTO_SIGNALP6_WEIGHTS_DIR and PROTO_MODEL_CACHE). A path set
# by hand that holds no package is an error (exit 1); nothing configured emits the skip sentinel
# (exit 64) so env builds and tests skip cleanly on un-provisioned hosts.
proto_resolve_weights_dir signalp6   # sets $WEIGHTS_DIR
if [ -n "${SIGNALP6_HOME:-}" ]; then
    PACKAGE_ROOT="$SIGNALP6_HOME"
    SOURCE="SIGNALP6_HOME"
else
    PACKAGE_ROOT="$WEIGHTS_DIR"
    SOURCE="PROTO_SIGNALP6_WEIGHTS_DIR / PROTO_MODEL_CACHE/signalp6/weights"
fi

if is_package_root "$PACKAGE_ROOT"; then
    if ! has_model "$PACKAGE_ROOT"; then
        echo "ERROR: the SignalP 6.0 package at ${PACKAGE_ROOT} (${SOURCE}) has no model weights." >&2
        echo "Expected one of: ${MODEL_FILES[*]}. Re-extract the DTU archive; it ships them in models/." >&2
        exit 1
    fi
    echo "[signalp6] Using SignalP 6.0 package at ${PACKAGE_ROOT}"
elif [ -n "${SIGNALP6_HOME:-}" ] || [ -n "${PROTO_SIGNALP6_WEIGHTS_DIR:-}" ]; then
    echo "ERROR: ${SOURCE} is set but ${PACKAGE_ROOT} is not a SignalP 6.0 package root." >&2
    echo "Point it at the extracted signalp-6-package directory, which holds ${MARKERS[*]}." >&2
    exit 1
else
    {
        echo "[proto-tools] ASSET_NOT_AVAILABLE: signalp6:package"
        echo "SignalP 6.0 is not provisioned; it is required by signalp6-predict."
        echo "License / access: DTU academic license, free for academic, non-profit and governmental"
        echo "users, gated behind per-user registration. Commercial use requires a license from DTU."
        echo "Provisioning steps (see the toolkit's SETUP.md for copy-paste commands):"
        echo "  1. Request the package at https://services.healthtech.dtu.dk/services/SignalP-6.0/"
        echo "     (Downloads tab). A download link is e-mailed to you once approved."
        echo "  2. Extract the archive; it holds a signalp-6-package directory with the model weights."
        echo "  3. Copy that directory's contents into ${WEIGHTS_DIR} (no environment variable"
        echo "     needed), or set SIGNALP6_HOME to the signalp-6-package directory."
    } >&2
    exit 64
fi

# SignalP 6.0 requires torch<2 (its 6.0h changelog: "not compatible with PyTorch 2.0+"). The
# distributed TorchScript weights are traced for CPU, so the CPU build is installed directly rather
# than through proto_install_pytorch, whose CUDA indexes carry no torch 1.x wheels for Python 3.11.
echo "Installing PyTorch 1.13.1 (CPU)..."
uv pip install "torch==1.13.1" --index-url https://download.pytorch.org/whl/cpu

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

# Install the staged package from a scratch copy without its model files: the build would
# otherwise write build/ and egg-info into the user's copy, and package the 1.6 GB weights into
# the env. The worker reads the weights from the staged package root instead.
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT
cp "$PACKAGE_ROOT/setup.py" "$PACKAGE_ROOT/README.md" "$PACKAGE_ROOT/requirements.txt" "$BUILD_DIR/"
[ -f "$PACKAGE_ROOT/pyproject.toml" ] && cp "$PACKAGE_ROOT/pyproject.toml" "$BUILD_DIR/"
mkdir -p "$BUILD_DIR/signalp/model_weights"
cp "$PACKAGE_ROOT"/signalp/*.py "$BUILD_DIR/signalp/"
cp -r "$PACKAGE_ROOT/signalp/conversion_utils" "$BUILD_DIR/signalp/"
echo "Installing the staged SignalP 6.0 package..."
uv pip install --no-deps "$BUILD_DIR"

echo "SignalP 6.0 setup complete!"
