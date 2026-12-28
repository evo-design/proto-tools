#!/bin/bash
# Setup script for the CodonFM (Encodon) standalone environment
set -euo pipefail
source standalone_helpers.sh

echo "Setting up CodonFM standalone environment..."

# CodonFM was published against torch 2.5.1; pin it so the vendored model matches upstream.
# torch 2.5.1 has no cu126 wheel, so when the auto-detected torch index is cu126 (or newer) uv's
# default first-index strategy can't find it. unsafe-best-match lets uv source torch 2.5.1 from
# PyPI (a CUDA build that runs on 12.6+ drivers) instead of failing.
# torch 2.5.1 has no aarch64 CUDA wheel, so aarch64 takes the recommended torch instead.
if [ "$(uname -m)" = "aarch64" ]; then
    proto_install_pytorch
else
    proto_install_pytorch "torch==2.5.1" --index-strategy unsafe-best-match
fi

echo "Installing dependencies from requirements.txt..."
uv pip install -r requirements.txt

# xformers has no aarch64 wheel. The vendored mha.py (marked "do not edit") only calls
# xformers.ops.memory_efficient_attention, so on aarch64 install a shim over torch SDPA.
if [ "$(uname -m)" = "aarch64" ]; then
    echo "aarch64: installing an xformers shim over torch scaled_dot_product_attention..."
    SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    mkdir -p "$SITE/xformers"
    : > "$SITE/xformers/__init__.py"
    cat > "$SITE/xformers/ops.py" <<'PY'
"""Shim for xformers.ops on aarch64, where xformers has no wheel."""

import torch.nn.functional as F


def memory_efficient_attention(query, key, value, attn_bias=None, p=0.0, scale=None, op=None):
    # xformers takes (batch, seq, heads, dim); SDPA takes (batch, heads, seq, dim).
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=p, scale=scale)
    return out.transpose(1, 2)
PY
fi

echo "Validating the complete vendored CodonFM import closure..."
python -c "from src.inference.encodon import EncodonInference"

echo "CodonFM setup complete!"
