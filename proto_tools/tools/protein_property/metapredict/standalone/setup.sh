#!/bin/bash
# Setup script for the metapredict standalone environment. The networks ship inside the
# metapredict wheel, so nothing else is downloaded.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up metapredict standalone environment..."
proto_install_pytorch
uv pip install -r requirements.txt
echo "metapredict setup complete!"
