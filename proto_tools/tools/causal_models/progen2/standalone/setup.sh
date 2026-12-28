#!/bin/bash
# Setup script for ProGen2 standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up ProGen2 standalone environment..."

proto_install_pytorch

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

echo "ProGen2 setup complete!"
