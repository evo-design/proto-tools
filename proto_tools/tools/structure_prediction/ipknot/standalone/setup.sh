#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

echo "Setting up IPknot standalone environment..."

echo "Downloading IPknot binary..."
proto_install_binary ipknot

echo "IPknot setup complete!"
