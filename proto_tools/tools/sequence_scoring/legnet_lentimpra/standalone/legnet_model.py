"""MPRA-LegNet network, re-implemented from autosome-ru/human_legnet ``model.py`` (MIT, Dmitry Penzar).

Module names, order and hyperparameters follow upstream ``model.py`` at commit a20dbc7 exactly, so the
published Lightning ``state_dict``s load with strict key and shape checks. Typed here for mypy;
upstream's training-only ``initialize_weights`` is left out.
"""

from typing import Any

import torch
import torch.nn.functional as F
from standalone_helpers import get_logger
from torch import nn

logger = get_logger(__name__)


class SELayer(nn.Module):  # type: ignore[misc]
    """Squeeze-and-excitation over channels."""

    def __init__(self, inp: int, reduction: int = 4) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(inp, int(inp // reduction)),
            nn.SiLU(),
            nn.Linear(int(inp // reduction), inp),
            nn.Sigmoid(),
        )

    def forward(self, x: Any) -> Any:
        """Run the block on a ``(batch, channels, length)`` tensor."""
        b, c, _ = x.size()
        y = x.view(b, c, -1).mean(dim=2)
        y = self.fc(y).view(b, c, 1)
        return x * y


class EffBlock(nn.Module):  # type: ignore[misc]
    """EfficientNet-style inverted bottleneck: expand, depthwise conv, SE, project."""

    def __init__(self, in_ch: int, ks: int, resize_factor: int) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        inner = in_ch * resize_factor
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, inner, kernel_size=1, padding="same", bias=False),
            nn.BatchNorm1d(inner),
            nn.SiLU(),
            nn.Conv1d(inner, inner, kernel_size=ks, groups=inner, padding="same", bias=False),
            nn.BatchNorm1d(inner),
            nn.SiLU(),
            SELayer(inner, reduction=resize_factor),
            nn.Conv1d(inner, in_ch, kernel_size=1, padding="same", bias=False),
            nn.BatchNorm1d(in_ch),
            nn.SiLU(),
        )

    def forward(self, x: Any) -> Any:
        """Run the block on a ``(batch, channels, length)`` tensor."""
        return self.block(x)


class LocalBlock(nn.Module):  # type: ignore[misc]
    """Convolution, batch norm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int, ks: int) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding="same", bias=False),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(),
        )

    def forward(self, x: Any) -> Any:
        """Run the block on a ``(batch, channels, length)`` tensor."""
        return self.block(x)


class ResidualConcat(nn.Module):  # type: ignore[misc]
    """Concatenate a block's output with its input along channels."""

    def __init__(self, fn: Any) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        self.fn = fn

    def forward(self, x: Any) -> Any:
        """Run the block on a ``(batch, channels, length)`` tensor."""
        return torch.concat([self.fn(x), x], dim=1)


class MapperBlock(nn.Module):  # type: ignore[misc]
    """Batch norm then a pointwise convolution."""

    def __init__(self, in_features: int, out_features: int) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Conv1d(in_features, out_features, kernel_size=1),
        )

    def forward(self, x: Any) -> Any:
        """Run the block on a ``(batch, channels, length)`` tensor."""
        return self.block(x)


class LegNet(nn.Module):  # type: ignore[misc]
    """Stem, residual EfficientNet stages with max pooling, mapper, global average pool, MLP head."""

    def __init__(
        self,
        in_ch: int,
        stem_ch: int,
        stem_ks: int,
        ef_ks: int,
        ef_block_sizes: list[int],
        pool_sizes: list[int],
        resize_factor: int,
    ) -> None:
        """Build the layers with upstream's module names."""
        super().__init__()
        if len(pool_sizes) != len(ef_block_sizes):
            raise ValueError("legnet_lentimpra: pool_sizes and ef_block_sizes must have the same length")
        self.stem = LocalBlock(in_ch, stem_ch, stem_ks)
        blocks = []
        in_ch = out_ch = stem_ch
        for pool_sz, out_ch in zip(pool_sizes, ef_block_sizes, strict=True):
            blocks.append(
                nn.Sequential(
                    ResidualConcat(EffBlock(in_ch, ef_ks, resize_factor)),
                    LocalBlock(in_ch * 2, out_ch, ef_ks),
                    nn.MaxPool1d(pool_sz) if pool_sz != 1 else nn.Identity(),
                )
            )
            in_ch = out_ch
        self.main = nn.Sequential(*blocks)
        self.mapper = MapperBlock(out_ch, out_ch * 2)
        self.head = nn.Sequential(
            nn.Linear(out_ch * 2, out_ch * 2),
            nn.BatchNorm1d(out_ch * 2),
            nn.SiLU(),
            nn.Linear(out_ch * 2, 1),
        )

    def forward(self, x: Any) -> Any:
        """Run the block on a ``(batch, channels, length)`` tensor."""
        x = self.stem(x)
        x = self.main(x)
        x = self.mapper(x)
        x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        return self.head(x).squeeze(-1)


def build_legnet(config: dict[str, Any]) -> LegNet:
    """Build the upstream ``LegNet`` for one cell type's ``config.json`` (``TrainingConfig.get_model``)."""
    if config.get("use_reverse_channel"):
        raise ValueError("legnet_lentimpra: checkpoints trained with a reverse-strand input channel are not supported")
    return LegNet(
        in_ch=4,
        stem_ch=int(config["stem_ch"]),
        stem_ks=int(config["stem_ks"]),
        ef_ks=int(config["ef_ks"]),
        ef_block_sizes=[int(v) for v in config["ef_block_sizes"]],
        pool_sizes=[int(v) for v in config["pool_sizes"]],
        resize_factor=int(config["resize_factor"]),
    )
