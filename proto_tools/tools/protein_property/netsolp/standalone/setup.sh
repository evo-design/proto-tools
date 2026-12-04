#!/bin/bash
# Setup script for the NetSolP standalone environment.
#
# NetSolP-1.0 is user-provisioned and is NOT auto-downloaded: DTU Health Tech distributes it as a
# 5.6 GB archive from its service page, and proto-tools leaves fetching it, and accepting the terms
# shown there, to the user. The archive is never vendored into this repository or baked into an image.
#
# Extract it once and either set NETSOLP_HOME to the extracted root (the directory holding models/),
# or point PROTO_NETSOLP_WEIGHTS_DIR (or PROTO_MODEL_CACHE/netsolp/weights) at it.
set -euo pipefail
source standalone_helpers.sh

ALPHABET_RELPATH="models/ESM12_alphabet.pkl"
DISTILLED_RELPATH="models/Solubility_ESM1b_distilled_quantized.onnx"

# ─── Fail-fast install precheck ─────────────────────────────────────────────
# Search the locations the runtime resolves: NETSOLP_HOME, then the managed weights cache.
# A path set by hand that is wrong fails (exit 1); nothing configured emits the skip sentinel (exit 64).
proto_resolve_weights_dir netsolp   # sets $WEIGHTS_DIR (default cache + overrides)
netsolp_found=""
netsolp_partial=""
for candidate in "${NETSOLP_HOME:-}" "${WEIGHTS_DIR:-}"; do
    if [ -n "$candidate" ] && [ -f "${candidate}/${ALPHABET_RELPATH}" ]; then
        if [ -f "${candidate}/${DISTILLED_RELPATH}" ]; then
            netsolp_found="$candidate"
            break
        fi
        netsolp_partial="$candidate"
    fi
done

netsolp_configured=""
[ -n "${NETSOLP_HOME:-}" ] && netsolp_configured="yes"
[ -n "${PROTO_NETSOLP_WEIGHTS_DIR:-}" ] && netsolp_configured="yes"

if [ -n "$netsolp_found" ]; then
    echo "[netsolp] Using NetSolP-1.0 install at ${netsolp_found}"
elif [ -n "$netsolp_partial" ]; then
    echo "ERROR: NetSolP at ${netsolp_partial} is missing ${DISTILLED_RELPATH}." >&2
    echo "The netsolp-1.0.ALL.tar.gz archive ships every model, so this extraction is incomplete; re-extract it." >&2
    exit 1
elif [ -n "$netsolp_configured" ]; then
    echo "ERROR: a NetSolP path is set but ${ALPHABET_RELPATH} was not found there." >&2
    echo "Checked NETSOLP_HOME / PROTO_NETSOLP_WEIGHTS_DIR / PROTO_MODEL_CACHE/netsolp/weights;" >&2
    echo "fix the path to the extracted NetSolP-1.0 root, the directory holding models/." >&2
    exit 1
else
    {
        echo "[proto-tools] ASSET_NOT_AVAILABLE: netsolp:install"
        echo "NetSolP-1.0 (${ALPHABET_RELPATH} and the ONNX models) is not provisioned; netsolp-predict needs it."
        echo "proto-tools does not download it. Provisioning steps (see the toolkit's SETUP.md):"
        echo "  1. Download netsolp-1.0.ALL.tar.gz (5.6 GB) from the Downloads section of"
        echo "     https://services.healthtech.dtu.dk/services/NetSolP-1.0/ , reading the terms shown there."
        echo "  2. Extract it. The ONNX models and the ESM alphabet are bundled, so nothing further is fetched."
        echo "  3. Move the extracted root into the managed cache so ${ALPHABET_RELPATH} is found with no"
        echo "     environment variable, or set NETSOLP_HOME / PROTO_NETSOLP_WEIGHTS_DIR to it."
    } >&2
    exit 64
fi

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

echo "NetSolP setup complete!"
