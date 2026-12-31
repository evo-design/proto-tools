#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

# The CUDA toolkit has no macOS packages, and JAX runs on cpu there
if [ "$(uname -s)" != "Darwin" ]; then
    proto_install_cuda_toolkit
fi
proto_install_jax

echo "Mock JAX multi-GPU tool setup complete"
