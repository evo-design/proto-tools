#!/bin/bash
# Install tRNAscan-SE 2.0.12 (with its Infernal dependency and bundled tRNA models) from bioconda.
set -euo pipefail
source standalone_helpers.sh

echo "Installing tRNAscan-SE 2.0.12 from bioconda..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "trnascan-se=2.0.12"

echo "tRNAscan-SE setup complete!"
