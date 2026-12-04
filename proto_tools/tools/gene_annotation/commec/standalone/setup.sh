#!/bin/bash
# Install the IBBIS Common Mechanism (commec) 2.1.0 with BLAST, HMMER and Infernal from bioconda.
# Python 3.13: commec 2.1.0 passes argparse deprecated=, which 3.12 rejects; bioconda does not cap it.
# The screening databases are a registered dataset (commec-databases), provisioned separately.
set -euo pipefail
source standalone_helpers.sh

echo "Installing commec 2.1.0 from bioconda..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "commec=2.1.0" "python=3.13"

echo "commec setup complete!"
