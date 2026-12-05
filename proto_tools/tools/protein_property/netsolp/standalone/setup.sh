#!/bin/bash
# Setup script for the NetSolP standalone environment.
#
# NetSolP-1.0 (code and models BSD-3-Clause, per the DTU download page) ships as one 5.6 GB archive.
# Unless NETSOLP_HOME points at an existing extraction, the archive is streamed once and only its
# models/ directory is extracted into the managed weights cache (PROTO_NETSOLP_WEIGHTS_DIR overrides).
set -euo pipefail
source standalone_helpers.sh

NETSOLP_URL="https://services.healthtech.dtu.dk/services/NetSolP-1.0/netsolp-1.0.ALL.tar.gz"
ALPHABET_RELPATH="models/ESM12_alphabet.pkl"
DISTILLED_RELPATH="models/Solubility_ESM1b_distilled_quantized.onnx"

proto_resolve_weights_dir netsolp   # sets $WEIGHTS_DIR (default cache + overrides)
if [ -n "${NETSOLP_HOME:-}" ]; then
    root="$NETSOLP_HOME"
    echo "[netsolp] Using NetSolP-1.0 install at ${root}"
else
    root="$WEIGHTS_DIR"
    proto_download_archive "$NETSOLP_URL" "$root" -z models
fi
for f in "$ALPHABET_RELPATH" "$DISTILLED_RELPATH"; do
    if [ ! -f "${root}/${f}" ]; then
        echo "ERROR: NetSolP install at ${root} is missing ${f}; it should be the extracted root holding models/." >&2
        exit 1
    fi
done

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

echo "NetSolP setup complete!"
