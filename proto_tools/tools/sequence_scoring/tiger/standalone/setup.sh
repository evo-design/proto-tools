#!/bin/bash
# Setup script for the TIGER standalone environment.
#
# TIGER (daklab/tiger) is user-staged: it ships under the NYGC single-user academic license,
# which says that downloading it constitutes acceptance and forbids redistributing it, so it
# is NOT auto-downloaded. Stage upstream's tiger.py, model/ and parameter pickles once (see the
# toolkit's SETUP.md) in the managed cache, or point PROTO_TIGER_WEIGHTS_DIR at them.
set -euo pipefail
source standalone_helpers.sh

# ─── Fail-fast staging precheck ─────────────────────────────────────────────
# Every staged file is pinned to the SHA-256 of upstream commit 744cee01 of the TIGER
# Hugging Face Space (davidaknowles/tiger), the version this wrapper was written against.
proto_resolve_weights_dir tiger   # sets $WEIGHTS_DIR (default cache + overrides)
declare -A STAGED_SHA256=(
    [tiger.py]=069c12912eaf939f9d335394264f13043666061b9bbd6beb661c0aeec6eaa868
    [calibration_params.pkl]=1a44d66715acdcecba71dd1423c416681f1299f6aa1c2b05bf9872a5cb6c5965
    [scoring_params.pkl]=3f9567d270fef42d72d78bb1b2f054553f0e9303c2808eebbef44bbc6733d950
    [model/saved_model.pb]=4331dfc2ceff3b436baa2e10ccaa863d4037bcfa0183195b3c0f43d44cda77fb
    [model/keras_metadata.pb]=3d0f11e71ac2a87c7492ffcffb4952fa20be69acdf5ae4a0892087fe0534518e
    [model/variables/variables.index]=0035b203f50d9313d7f7ac80c15b3dfaadec5b492f038cd7dda558405a320310
    [model/variables/variables.data-00000-of-00001]=dc7545a4e0c508a5d1149a9bb83b0976d66f678515b49f4306c9ef3fbdfc72a5
)
missing=()
mismatched=()
for staged in "${!STAGED_SHA256[@]}"; do
    actual="$(proto_sha256 "${WEIGHTS_DIR}/${staged}")"
    if [ -z "$actual" ]; then
        missing+=("$staged")
    elif [ "$actual" != "${STAGED_SHA256[$staged]}" ]; then
        mismatched+=("$staged")
    fi
done

if [ "${#mismatched[@]}" -gt 0 ]; then
    echo "ERROR: staged TIGER files in ${WEIGHTS_DIR} do not match the pinned version: ${mismatched[*]}" >&2
    echo "Re-stage them from commit 744cee01 of the TIGER Space (see SETUP.md)." >&2
    exit 1
elif [ "${#missing[@]}" -gt 0 ] && [ -n "${PROTO_TIGER_WEIGHTS_DIR:-}" ]; then
    echo "ERROR: PROTO_TIGER_WEIGHTS_DIR=${PROTO_TIGER_WEIGHTS_DIR} is missing: ${missing[*]}" >&2
    echo "Point it at a directory holding tiger.py, the two parameter pickles and model/ (see SETUP.md)." >&2
    exit 1
elif [ "${#missing[@]}" -gt 0 ]; then
    {
        echo "[proto-tools] ASSET_NOT_AVAILABLE: tiger:weights"
        echo "TIGER (tiger.py, model/, calibration_params.pkl, scoring_params.pkl) is not staged in ${WEIGHTS_DIR}."
        echo "License / access: NYGC single-user academic license; downloading TIGER constitutes acceptance."
        echo "Provisioning steps (see the toolkit's SETUP.md for copy-paste commands):"
        echo "  1. Read the license at https://huggingface.co/spaces/davidaknowles/tiger/blob/main/LICENSE.txt."
        echo "  2. If you accept it, download the Space at commit 744cee01."
        echo "  3. Copy tiger.py, the two .pkl files and model/ into ${WEIGHTS_DIR},"
        echo "     or set PROTO_TIGER_WEIGHTS_DIR to the downloaded directory."
    } >&2
    exit 64
fi
echo "[tiger] Using staged TIGER at ${WEIGHTS_DIR}"

uv pip install -r requirements.txt

python -c "import tensorflow as tf; print('TIGER OK: TF', tf.__version__)"
echo "TIGER setup complete!"
