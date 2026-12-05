#!/bin/bash
# REBECA: PyTorch plus the two published pre-trained CNN-LSTM checkpoints from Zenodo record 11081336.
set -euo pipefail
source standalone_helpers.sh

echo "Setting up REBECA standalone environment..."
proto_install_pytorch
uv pip install -r requirements.txt

# The checkpoints are two 4.7 MB members of the 12.5 GB rebeca.zip; fetch_checkpoints.py reads
# just those members with HTTP Range requests and checks each against its SHA-256:
#   kuo_all.pth  experiments/exp_142_rep_random/starting_model.pth
#   fepb.pth     experiments/exp_123_random/starting_model.pth
proto_resolve_weights_dir rebeca
python fetch_checkpoints.py "$WEIGHTS_DIR"

python -c "import torch; print('REBECA OK: torch', torch.__version__)"
echo "REBECA setup complete!"
