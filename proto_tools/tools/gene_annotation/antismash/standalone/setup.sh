#!/bin/bash
# Install antiSMASH 8.0.4 from bioconda (with its HMMER, DIAMOND, BLAST+ and prodigal) and xz for unpacking its databases.
# The databases are a registered dataset (antismash-databases), provisioned separately.
set -euo pipefail
source standalone_helpers.sh

echo "Installing antiSMASH 8.0.4 from bioconda..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "antismash=8.0.4" xz

# Prepare antiSMASH's packaged module data (aggregate and press its detection HMMs, build CSS).
# A database path containing "mounted_at_runtime" makes every module skip the large databases,
# as antiSMASH's own Docker build does, so only the packaged data is prepared here.
export MPLCONFIGDIR="$(mktemp -d)"
"$VENV_PATH/bin/antismash" --prepare-data --databases "$VENV_PATH/databases_mounted_at_runtime" --cpus 1
"$VENV_PATH/bin/antismash" --check-prereqs --databases "$VENV_PATH/databases_mounted_at_runtime" --cpus 1

echo "antiSMASH setup complete!"
