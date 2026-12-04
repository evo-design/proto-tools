#!/bin/bash
# Setup script for the PARM standalone environment.
#
# PARM (https://github.com/vansteensellab/PARM) is user-provisioned. Its code and pre-trained
# models are licensed only to users who agree to the Oncode Evaluation Software License
# Agreement, which also forbids distributing the software, so this script never downloads
# them and they are never vendored into this repository or baked into an image.
#
# Stage the upstream repository root (the directory holding PARM/ and pre_trained_models/)
# in the managed cache, PROTO_MODEL_CACHE/parm/weights, or point PROTO_PARM_WEIGHTS_DIR at it.
set -euo pipefail
source standalone_helpers.sh

# The cell lines upstream ships pre-trained models for. Keep in sync with PARM_CELL_TYPES.
PARM_CELLS="AGS HAP1 HCT116 HEK293 HepG2 K562 LNCaP MCF7 U2OS"
PACKAGE_FILES="PARM/PARM_utils_load_model.py PARM/PARM_predict.py PARM/PARM_misc.py"

# ─── Fail-fast staging precheck ─────────────────────────────────────────────
# proto_resolve_weights_dir honors PROTO_PARM_WEIGHTS_DIR, PROTO_MODEL_CACHE and the PROTO_HOME
# default, so a copy staged in the default cache is found without any variable. A staged
# package with incomplete models, or a variable pointing somewhere without the package, is a
# misconfiguration (exit 1). Nothing staged at all emits the skip sentinel (exit 64).
proto_resolve_weights_dir parm   # sets $WEIGHTS_DIR
PARM_ROOT="$WEIGHTS_DIR"

missing_package=""
for file in $PACKAGE_FILES; do
    [ -f "${PARM_ROOT}/${file}" ] || missing_package="${missing_package} ${file}"
done
missing_models=""
for cell in $PARM_CELLS; do
    if ! compgen -G "${PARM_ROOT}/pre_trained_models/${cell}/*.parm" > /dev/null; then
        missing_models="${missing_models} ${cell}"
    fi
done

if [ -z "$missing_package" ] && [ -z "$missing_models" ]; then
    echo "[parm] Using PARM staged at ${PARM_ROOT}"
elif [ -z "$missing_package" ]; then
    echo "ERROR: PARM at ${PARM_ROOT} has no pre-trained models for:${missing_models}." >&2
    echo "Copy the upstream repository's pre_trained_models/ directory next to its PARM/ package." >&2
    exit 1
elif [ -n "${PROTO_PARM_WEIGHTS_DIR:-}" ]; then
    echo "ERROR: PROTO_PARM_WEIGHTS_DIR is set, but ${PARM_ROOT} is missing:${missing_package}." >&2
    echo "Point it at the root of a PARM checkout (the directory holding PARM/ and pre_trained_models/)." >&2
    exit 1
else
    {
        echo "[proto-tools] ASSET_NOT_AVAILABLE: parm:repo"
        echo "PARM (code and pre-trained models) is not staged; it is required by the parm-score tool."
        echo "License: Oncode Evaluation Software License Agreement. PARM is licensed only to users"
        echo "who agree to its terms: evaluation and academic research use, no distribution, no"
        echo "derivative works. Commercial use: contact valorization@oncode.nl (Oncode file no. 2022-022)."
        echo "Provisioning steps (see the toolkit's SETUP.md for copy-paste commands):"
        echo "  1. Read the LICENSE at https://github.com/vansteensellab/PARM and decide whether you agree."
        echo "  2. Clone the repository (it ships the pre-trained models in pre_trained_models/)."
        echo "  3. Copy the checkout into ${PARM_ROOT} so it is found automatically, or set"
        echo "     PROTO_PARM_WEIGHTS_DIR to the checkout root."
    } >&2
    exit 64
fi

proto_install_pytorch

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

echo "PARM setup complete!"
