#!/bin/bash
# Install Cas-OFFinder 2.4.1 from bioconda with the pocl OpenCL CPU runtime.
set -euo pipefail
source standalone_helpers.sh

# pocl compiles and links its OpenCL kernels at run time, so the env also needs a linker (binutils).
echo "Installing Cas-OFFinder 2.4.1, pocl and binutils..."
"$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge -c bioconda "cas-offinder=2.4.1" pocl-cpu binutils

echo "Cas-OFFinder setup complete!"
