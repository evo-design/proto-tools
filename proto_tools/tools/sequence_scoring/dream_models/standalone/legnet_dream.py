"""DREAM 2022 LegNet network, re-implemented from autosome-ru/LegNet ``legnet/model.py`` (MIT, autosome-ru).

Module names, order and hyperparameters follow upstream ``model.py`` at commit a2cdc76 exactly, so the
published ``models/dream2022/model_80.pth`` ``state_dict`` loads with strict key and shape checks. The
squeeze-and-excite layer's low-rank bilinear term is tensorly-torch's ``TRL``, as upstream. Typed here
for mypy; upstream's training-only weight initialisation is left out.
"""

from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F
from standalone_helpers import get_logger
from torch import nn

logger = get_logger(__name__)

# Hyperparameters of the autosome.org DREAM 2022 submission (LegNet scripts/dream2022/test.sh).
DREAM_SEQSIZE = 150
DREAM_BLOCK_SIZES = (256, 128, 128, 64, 64, 64, 64)
DREAM_KERNEL_SIZE = 7
DREAM_RESIZE_FACTOR = 4
DREAM_SE_REDUCTION = 4
DREAM_FINAL_CH = 18


class Bilinear(nn.Module):  # type: ignore[misc]
    """Low-rank pairwise-product layer (upstream ``Bilinear``): a tensor regression on ``x x^T``."""

    def __init__(self, n: int, out: int, rank: float, bias: bool) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        from tltorch import TRL  # type: ignore[import-not-found]

        self.trl = TRL((n, n), out, bias=bias, rank=rank)

    def forward(self, x: Any) -> Any:
        """Apply the tensor regression to the outer product of each feature vector with itself."""
        x = x.unsqueeze(dim=-1)
        return self.trl(x @ x.transpose(-1, -2))


class Concater(nn.Module):  # type: ignore[misc]
    """Concatenate a module's output after its input along the last dimension."""

    def __init__(self, module: Any) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        self.mod = module

    def forward(self, x: Any) -> Any:
        """Return ``[x, mod(x)]``."""
        return torch.concat((x, self.mod(x)), dim=-1)


class SELayer(nn.Module):  # type: ignore[misc]
    """Squeeze-and-excite with a bilinear interaction term (upstream ``SELayer``)."""

    def __init__(self, inp: int, oup: int, reduction: int) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        mid = int(inp // reduction)
        self.fc = nn.Sequential(
            nn.Linear(oup, mid),
            nn.SiLU(),
            nn.Linear(mid, mid),
            Concater(Bilinear(mid, mid // 2, rank=0.5, bias=True)),
            nn.SiLU(),
            nn.Linear(mid + mid // 2, oup),
            nn.Sigmoid(),
        )

    def forward(self, x: Any) -> Any:
        """Reweight the channels of a ``(batch, channels, length)`` tensor."""
        b, c, _ = x.size()
        y = x.view(b, c, -1).mean(dim=2)
        y = self.fc(y).view(b, c, 1)
        return x * y


def _conv(in_ch: int, out_ch: int, ks: int, groups: int = 1) -> Any:
    return nn.Conv1d(in_ch, out_ch, kernel_size=ks, groups=groups, padding="same", bias=False)


class SeqNN(nn.Module):  # type: ignore[misc]
    """LegNet as submitted to DREAM 2022: EfficientNet-style blocks, an 18-bin soft-classification head.

    Input is ``(batch, 6, length)``: A, G, C, T one-hot channels, a reverse-strand flag and a singleton
    flag. ``forward`` returns the expected bin (0-17) under the predicted bin distribution.
    """

    def __init__(
        self,
        block_sizes: tuple[int, ...] = DREAM_BLOCK_SIZES,
        ks: int = DREAM_KERNEL_SIZE,
        resize_factor: int = DREAM_RESIZE_FACTOR,
        se_reduction: int = DREAM_SE_REDUCTION,
        final_ch: int = DREAM_FINAL_CH,
    ) -> None:
        """Build the layers with upstream's module names (``use_single_channel=True``)."""
        super().__init__()
        self.block_sizes = block_sizes
        blocks: dict[str, Any] = {
            "blc0": nn.Sequential(_conv(6, block_sizes[0], ks), nn.BatchNorm1d(block_sizes[0]), nn.SiLU())
        }
        for ind, (prev_sz, sz) in enumerate(pairwise(block_sizes)):
            inner = sz * resize_factor
            blocks[f"inv_res_blc{ind}"] = nn.Sequential(
                _conv(prev_sz, inner, 1),
                nn.BatchNorm1d(inner),
                nn.SiLU(),
                _conv(inner, inner, ks, groups=inner // 2),
                nn.BatchNorm1d(inner),
                nn.SiLU(),
                SELayer(prev_sz, inner, reduction=se_reduction),
                _conv(inner, prev_sz, 1),
                nn.BatchNorm1d(prev_sz),
                nn.SiLU(),
            )
            blocks[f"resize_blc{ind}"] = nn.Sequential(_conv(2 * prev_sz, sz, ks), nn.BatchNorm1d(sz), nn.SiLU())
        self.seqextractor = nn.ModuleDict(blocks)
        self.mapper = nn.Sequential(nn.Conv1d(block_sizes[-1], final_ch, kernel_size=1, padding="same"), nn.SiLU())
        self.register_buffer("bins", torch.arange(start=0, end=final_ch, step=1, requires_grad=False))

    def forward(self, x: Any) -> Any:
        """Predict the expected expression bin for each sequence in the batch."""
        x = self.seqextractor["blc0"](x)
        for i in range(len(self.block_sizes) - 1):
            x = torch.cat([x, self.seqextractor[f"inv_res_blc{i}"](x)], dim=1)
            x = self.seqextractor[f"resize_blc{i}"](x)
        x = F.adaptive_avg_pool1d(self.mapper(x), 1).squeeze(2)
        return (F.softmax(x, dim=1) * self.bins).sum(dim=1)
