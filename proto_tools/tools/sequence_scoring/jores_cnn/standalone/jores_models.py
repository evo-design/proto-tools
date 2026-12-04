"""EUGENe Jores21CNN and Hybrid architectures, rebuilt to load the published Jores 2021 checkpoints.

Re-implements the two model classes from eugene-tools 0.0.4 (``eugene/models/_custom_models.py``,
``eugene/models/_base_models.py`` and ``eugene/models/base/``, MIT, Adam Klie), the release whose model
code matches the commit the checkpoints were trained with. Parameter names and layer order are
kept so the checkpoints' ``state_dict`` loads with ``strict=True``. eugene-tools itself pins
pytorch-lightning 1.5.10 and torch < 2, so it is not installed here; only the forward pass is needed.

Upstream ``BiConv1D`` calls ``F.dropout`` without ``training=``, so its dropout also runs at
inference and Jores21CNN predictions vary from call to call. That behaviour is kept here unchanged:
the published checkpoints were trained and benchmarked with it, and the tool averages passes on request.
"""

from typing import Any

import torch
import torch.nn.functional as F
from standalone_helpers import get_logger
from torch import nn

logger = get_logger(__name__)

SEQUENCE_LENGTH = 170


class BiConv1D(nn.Module):  # type: ignore[misc]
    """Shared-weight convolutions applied with each kernel and its flipped copy, summed.

    The "reverse" pass flips the kernel along its filter and input-channel axes (not position),
    exactly as upstream does; the checkpoints were trained with that operation.
    """

    def __init__(
        self, filters: int, kernel_size: int, input_size: int = 4, layers: int = 1, dropout_rate: float = 0.15
    ):
        """Create ``layers`` kernels; the first maps ``input_size`` channels to ``filters``."""
        super().__init__()
        self.dropout_rate = dropout_rate
        self.kernels = nn.ParameterList()
        self.biases = nn.ParameterList()
        for layer in range(layers):
            in_channels = input_size if layer == 0 else filters
            self.kernels.append(nn.Parameter(torch.zeros(filters, in_channels, kernel_size)))
            self.biases.append(nn.Parameter(torch.zeros(filters)))

    def _layer(self, x: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        x = F.conv1d(x, kernel, stride=1, padding="same")
        x = torch.add(x.transpose(1, 2), bias).transpose(1, 2)
        # As upstream: no ``training=`` argument, so this dropout is active in eval mode too
        return F.dropout(F.relu(x), p=self.dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the forward-kernel and flipped-kernel stacks."""
        x_fwd = x
        x_rev = x
        for kernel, bias in zip(self.kernels, self.biases, strict=True):
            x_fwd = self._layer(x_fwd, kernel, bias)
            x_rev = self._layer(x_rev, torch.flip(kernel, dims=[0, 1]), bias)
        return torch.add(x_fwd, x_rev)


class Jores21CNN(nn.Module):  # type: ignore[misc]
    """PyTorch port (by EUGENe) of the Jores et al. 2021 promoter CNN."""

    def __init__(
        self,
        input_len: int,
        output_dim: int,
        filters: int = 128,
        kernel_size: int = 13,
        layers: int = 2,
        dropout: float = 0.15,
        hidden_dim: int = 64,
        **_: Any,
    ):
        """Build the BiConv1D stack, a same-padded conv and a two-layer head."""
        super().__init__()
        self.biconv = BiConv1D(filters=filters, kernel_size=kernel_size, layers=layers, dropout_rate=dropout)
        self.conv = nn.Conv1d(filters, filters, kernel_size=kernel_size, stride=1, padding="same")
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(input_len * filters, hidden_dim)
        self.batchnorm = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map one-hot ``(N, 4, L)`` sequences to ``(N, output_dim)`` predictions."""
        x = self.biconv(x)
        x = self.dropout(F.relu(self.conv(x)))
        x = F.relu(self.batchnorm(self.fc(x.view(x.shape[0], -1))))
        return self.fc2(x)


class _Wrapped(nn.Module):  # type: ignore[misc]
    """Holds ``module`` so parameter names carry upstream's ``.module.`` infix."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module


def _conv_stack(
    channels: list[int],
    conv_kernels: list[int],
    pool_kernels: list[int],
    pool_strides: list[int] | None = None,
    dropout_rates: float | list[float] = 0.0,
    batchnorm: bool = False,
    activation: str = "relu",
    omit_final_pool: bool = False,
) -> nn.Sequential:
    """Upstream ``BasicConv1D``: conv, activation, max-pool, dropout, batchnorm per layer."""
    if activation != "relu":
        raise ValueError(f"unsupported conv activation {activation!r}")
    strides = pool_kernels if pool_strides is None else pool_strides
    rates = [dropout_rates] * len(channels) if isinstance(dropout_rates, float | int) else dropout_rates
    net: list[nn.Module] = []
    for i in range(1, len(channels)):
        net += [nn.Conv1d(channels[i - 1], channels[i], kernel_size=conv_kernels[i - 1]), nn.ReLU()]
        if not (omit_final_pool and i == len(channels) - 1):
            net.append(nn.MaxPool1d(kernel_size=pool_kernels[i - 1], stride=strides[i - 1]))
        if dropout_rates != 0.0:
            net.append(nn.Dropout(rates[i - 1]))
        if batchnorm:
            net.append(nn.BatchNorm1d(channels[i]))
    return nn.Sequential(*net)


def _fc_stack(dims: list[int], dropout_rate: float = 0.0, batchnorm: bool = False) -> nn.Sequential:
    """Upstream ``BuildFullyConnected``: linear, ReLU, dropout, batchnorm, then a final linear."""
    net: list[nn.Module] = []
    for i in range(1, len(dims) - 1):
        net += [nn.Linear(dims[i - 1], dims[i]), nn.ReLU()]
        if dropout_rate:
            net.append(nn.Dropout(dropout_rate))
        if batchnorm:
            net.append(nn.BatchNorm1d(dims[i]))
    net.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*net)


class Hybrid(nn.Module):  # type: ignore[misc]
    """EUGENe single-strand ``Hybrid``: conv stack, unidirectional LSTM, fully connected head."""

    def __init__(
        self,
        output_dim: int,
        conv_kwargs: dict[str, Any],
        rnn_kwargs: dict[str, Any],
        fc_kwargs: dict[str, Any],
        strand: str = "ss",
        **_: Any,
    ):
        """Build the layers named as in upstream (``convnet.module``, ``recurrentnet.module``, ``fcnet.module``)."""
        super().__init__()
        if strand != "ss":
            raise ValueError(f"only single-strand Hybrid models are supported, got strand={strand!r}")
        rnn = dict(rnn_kwargs)
        hidden = rnn.pop("output_dim")
        if rnn.pop("unit_type", "lstm") != "lstm" or rnn.pop("bidirectional", False):
            raise ValueError("only unidirectional LSTM Hybrid models are supported")
        self.convnet = _Wrapped(_conv_stack(**conv_kwargs))
        self.recurrentnet = _Wrapped(nn.LSTM(input_size=conv_kwargs["channels"][-1], hidden_size=hidden, **rnn))
        fc = dict(fc_kwargs)
        self.fcnet = _Wrapped(_fc_stack([hidden, *fc.pop("hidden_dims", []), output_dim], **fc))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map one-hot ``(N, 4, L)`` sequences to ``(N, output_dim)`` predictions from the last LSTM step."""
        x = self.convnet.module(x).transpose(1, 2)
        out, _ = self.recurrentnet.module(x)
        return self.fcnet.module(out[:, -1, :])


def build_model(hyper_parameters: dict[str, Any]) -> nn.Module:
    """Instantiate the architecture whose hyperparameters a EUGENe checkpoint saved.

    A ``Hybrid`` checkpoint saves its ``conv_kwargs``/``rnn_kwargs``; a ``Jores21CNN`` saves
    ``filters``/``kernel_size``/``layers``. Neither records its class name.
    """
    if hyper_parameters.get("output_dim") != 1:
        raise ValueError(
            f"jores_cnn: expected a single-output checkpoint, got output_dim={hyper_parameters.get('output_dim')!r}"
        )
    if "conv_kwargs" in hyper_parameters and "rnn_kwargs" in hyper_parameters:
        return Hybrid(**hyper_parameters)
    if {"filters", "kernel_size", "layers"} <= hyper_parameters.keys():
        if hyper_parameters.get("input_len") != SEQUENCE_LENGTH:
            raise ValueError(
                f"jores_cnn: Jores21CNN checkpoint has input_len={hyper_parameters.get('input_len')!r}, not {SEQUENCE_LENGTH}"
            )
        return Jores21CNN(**hyper_parameters)
    raise ValueError("jores_cnn: checkpoint hyperparameters match neither EUGENe Jores21CNN nor Hybrid")
