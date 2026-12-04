#!/bin/bash
# Setup script for the AIUPred standalone environment.
#
# AIUPred is installed from its public GitHub repository at a pinned commit. The network weights
# (embedding, disorder and binding decoders) ship inside the package, so there is no separate
# weights download. AIUPred is free for academic users only (ELTE academic license, see
# license.yaml); installing it is subject to those terms.
set -euo pipefail
source standalone_helpers.sh

proto_install_pytorch

echo "Installing AIUPred and remaining dependencies..."
uv pip install -r requirements.txt

echo "AIUPred setup complete!"
