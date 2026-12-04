#!/bin/bash
set -euo pipefail

echo "Setting up OSTIR standalone environment..."
# OSTIR calls ViennaRNA through its Python bindings (the RNA module), which the
# ViennaRNA wheel provides. The RNAfold command-line programs are not needed.
uv pip install -r requirements.txt
echo "OSTIR setup complete!"
