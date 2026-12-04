#!/bin/bash
# Install TransTermHP 2.09 (transterm binary and its expterm.dat background) from bioconda.
set -euo pipefail
source standalone_helpers.sh

echo "Installing TransTermHP 2.09 from bioconda..."
"$MAMBA_BIN" install -p "$VENV_PATH" -c bioconda -c conda-forge -y "transtermhp=2.09"

echo "TransTermHP setup complete!"
