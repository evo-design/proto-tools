#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

echo "Setting up MinCED standalone environment..."

echo "Installing Python dependencies..."
uv pip install -r requirements.txt

# minced is a wrapper script that runs minced.jar with this env's Java.
"$MAMBA_BIN" install -p "$VENV_PATH" -c conda-forge -y openjdk

echo "Downloading MinCED..."
proto_install_binary minced

echo "MinCED setup complete!"
