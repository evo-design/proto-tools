#!/bin/bash
set -euo pipefail

echo "Setting up Rule Set 3 standalone environment..."
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    # rs3 needs LightGBM 3.3.5, which has no macOS arm64 wheel on PyPI; conda-forge builds it
    "$MAMBA_BIN" install -y -p "$VENV_PATH" -c conda-forge "lightgbm=3.3.5"
fi
uv pip install -r requirements.txt
echo "Rule Set 3 setup complete!"
