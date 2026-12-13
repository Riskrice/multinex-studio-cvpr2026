"""Lightweight neural building blocks for Multinex (CVPR 2026).

Includes:
  - ``LayerNormalization``: Channel-first wrapper around ``nn.LayerNorm``.
  - ``SEBlock``: Squeeze-and-Excitation channel recalibration with tanh gating.
  - ``MSEFBlock``: Multi-Scale Efficient Feature fusion block combining local
    depthwise convolution with global SE channel modulation via multiplicative gating.
  - ``DWSeparableConv`` & ``ConvBNAct``: Lightweight spatial mixing blocks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

ActivationSpec = None | str | nn.Module | type[nn.Module]


def make_activation(act: ActivationSpec) -> nn.Module:
    """Resolve an activation specification (name, class, or instance) to an ``nn.Module``."""
    if act is None:
        return nn.Identity()
    if isinstance(act, nn.Module):
        return act
    if isinstance(act, str):
        key = act.lower()
        if key in ("silu", "swish"):
            return nn.SiLU()
        if key == "relu":
            return nn.ReLU(inplace=True)
        if key == "gelu":
            return nn.GELU()
        if key in ("lrelu", "leakyrelu"):
            return nn.LeakyReLU(0.1, inplace=True)
        if key == "prelu":
            return nn.PReLU()
        return nn.SiLU()
    if isinstance(act, type):
        return act()
    return nn.SiLU()


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


class LayerNormalization(nn.Module):
    """Channel-last ``nn.LayerNorm`` applied to NCHW feature maps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention with ``ReLU -> tanh`` channel gating."""

    def __init__(self, input_channels: int, reduction_ratio: int = 16) -> None:
        super().__init__()
        hidden = max(1, input_channels // reduction_ratio)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(input_channels, hidden)
        self.fc2 = nn.Linear(hidden, input_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, _, _ = x.size()
        y = self.pool(x).reshape(batch_size, num_channels)
        y = F.relu(self.fc1(y))
        y = torch.tanh(self.fc2(y))
        y = y.reshape(batch_size, num_channels, 1, 1)
        return x * y


class MSEFBlock(nn.Module):
    """Multi-Scale Efficient Feature (MSEF) Fusion Block.

    Computes:
        x_hat = LayerNorm(x)  (when ``use_layernorm=True``, i.e. Multinex 45K)
        x1    = DWConv3x3(x_hat)
        x2    = SEBlock(x_hat)
        out   = (x1 * x2) + x
    """

    def __init__(
        self,
        ch: int,
        reduction_ratio: int = 16,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.use_layernorm = use_layernorm
        if use_layernorm:
            self.layer_norm = LayerNormalization(ch)
        self.depthwise_conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch)
        self.se_attn = SEBlock(ch, reduction_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.layer_norm(x) if self.use_layernorm else x
        x1 = self.depthwise_conv(feat)
        x2 = self.se_attn(feat)
        return (x1 * x2) + x


class DWSeparableConv(nn.Module):
    """Depthwise separable convolution followed by BatchNorm and activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        p: int = 1,
        act: ActivationSpec = "SiLU",
        bn: bool = True,
    ) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, s, p, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.act = make_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class ConvBNAct(nn.Module):
    """Standard convolution followed by BatchNorm and activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        p: int = 1,
        act: ActivationSpec = "SiLU",
        bn: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.act = make_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))
