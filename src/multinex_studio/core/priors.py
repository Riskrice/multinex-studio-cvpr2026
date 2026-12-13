"""Analytic Multi-Prior Illumination and Chrominance Extractors.

Implements the zero-parameter, closed-form physical and color-space prior stacks
from:
    "Multinex: Lightweight Low-Light Image Enhancement via Multi-prior Retinex"
    Brateanu, Mu, Ancuti, and Ancuti — CVPR 2026 (arXiv:2604.10359).

Rather than relying on a single color space (e.g. sRGB or HSV alone), Multinex
extracts complementary analytic illumination and chrominance representations
directly from the input RGB tensor to stabilize exposure correction and prevent
color distortion under extreme low-light degradation.
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_ILLUM_FLAGS: dict[str, bool] = {
    "mean": True,
    "rec709": True,
    "vmax": True,
    "lightness": True,
    "ycgco": True,
    "l2norm": True,
}

PAPER_OPTIMAL_ILLUM_FLAGS: dict[str, bool] = {
    "mean": False,
    "rec709": True,
    "vmax": True,
    "lightness": True,
    "ycgco": False,
    "l2norm": True,
}

DEFAULT_CHROMA_FLAGS: dict[str, bool] = {
    "yuv_uv": True,
    "ycbcr_cbcr": True,
    "opponent": True,
    "chroma_rg": True,
    "hsv_s": True,
}

PAPER_OPTIMAL_CHROMA_FLAGS: dict[str, bool] = {
    "yuv_uv": False,
    "ycbcr_cbcr": True,
    "opponent": False,
    "chroma_rg": True,
    "hsv_s": True,
}


class IlluminationExtractor(nn.Module):
    """Extracts up to 6 single-operation analytic illumination prior maps.

    Given an RGB image tensor ``x`` of shape ``(B, 3, H, W)`` in ``[0, 1]``:
      - ``mean``:      (R + G + B) / 3
      - ``rec709``:    0.2126 * R + 0.7152 * G + 0.0722 * B   (ITU-R BT.709 Luma)
      - ``vmax``:      max(R, G, B)                           (HSV Value / Retinex Max-RGB)
      - ``lightness``: 0.5 * (max(R, G, B) + min(R, G, B))    (HSL Lightness)
      - ``ycgco``:     0.25 * R + 0.50 * G + 0.25 * B         (YCgCo Luma)
      - ``l2norm``:    sqrt(R^2 + G^2 + B^2 + eps)            (Euclidean spectral energy)
    """

    def __init__(
        self,
        use_flags: dict[str, bool] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.use: dict[str, bool] = (
            dict(DEFAULT_ILLUM_FLAGS)
            if use_flags is None
            else {**DEFAULT_ILLUM_FLAGS, **use_flags}
        )
        self.eps = eps

        self.register_buffer(
            "w_rec709",
            torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "w_ycgco",
            torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.order: list[str] = [k for k in DEFAULT_ILLUM_FLAGS if self.use.get(k, False)]

    @property
    def num_channels(self) -> int:
        return len(self.order)

    @property
    def channel_names(self) -> list[str]:
        return list(self.order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and (x.ndim != 4 or x.shape[1] != 3):
            raise ValueError(f"Expected input of shape (B, 3, H, W), got {tuple(x.shape)}")

        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        maps: list[torch.Tensor] = []

        if self.use.get("mean", False):
            maps.append((r + g + b) / 3.0)
        if self.use.get("rec709", False):
            maps.append((x * self.w_rec709).sum(dim=1, keepdim=True))
        if self.use.get("vmax", False):
            maps.append(torch.maximum(r, torch.maximum(g, b)))
        if self.use.get("lightness", False):
            mx = torch.maximum(r, torch.maximum(g, b))
            mn = torch.minimum(r, torch.minimum(g, b))
            maps.append(0.5 * (mx + mn))
        if self.use.get("ycgco", False):
            maps.append((x * self.w_ycgco).sum(dim=1, keepdim=True))
        if self.use.get("l2norm", False):
            maps.append(torch.sqrt(r * r + g * g + b * b + self.eps))

        if not maps:
            return x.new_zeros((x.shape[0], 0, x.shape[2], x.shape[3]))
        return torch.cat(maps, dim=1)

    def extract_named(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return a mapping from prior name to its ``(B, 1, H, W)`` tensor."""
        stack = self.forward(x)
        return {name: stack[:, idx : idx + 1] for idx, name in enumerate(self.order)}


class ChrominanceExtractor(nn.Module):
    """Extracts up to 9 analytic chrominance prior maps across 5 color families.

    Given an RGB image tensor ``x`` of shape ``(B, 3, H, W)`` in ``[0, 1]``:
      - ``yuv_uv``     (2 ch): BT.601 chrominance U, V
      - ``ycbcr_cbcr`` (2 ch): BT.601 linear chrominance Cb, Cr
      - ``opponent``   (2 ch): Opponent color axes O1 = (R-G)/sqrt(2), O2 = (R+G-2B)/sqrt(6)
      - ``chroma_rg``  (2 ch): Illumination-invariant normalized chromaticity r, g
      - ``hsv_s``      (1 ch): HSV saturation S = (max - min) / max(max, eps)
    """

    def __init__(
        self,
        use_flags: dict[str, bool] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.use: dict[str, bool] = (
            dict(DEFAULT_CHROMA_FLAGS)
            if use_flags is None
            else {**DEFAULT_CHROMA_FLAGS, **use_flags}
        )
        self.eps = eps

        self.register_buffer(
            "yuv_U",
            torch.tensor([-0.14713, -0.28886, 0.436], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "yuv_V",
            torch.tensor([0.61500, -0.51499, -0.10001], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "ycbcr_Cb",
            torch.tensor([-0.168736, -0.331264, 0.5], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "ycbcr_Cr",
            torch.tensor([0.5, -0.418688, -0.081312], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "opp_O1",
            torch.tensor([1.0, -1.0, 0.0], dtype=torch.float32).view(1, 3, 1, 1) / (2.0**0.5),
        )
        self.register_buffer(
            "opp_O2",
            torch.tensor([1.0, 1.0, -2.0], dtype=torch.float32).view(1, 3, 1, 1) / (6.0**0.5),
        )

        order: list[str] = []
        if self.use.get("yuv_uv", False):
            order.extend(["U", "V"])
        if self.use.get("ycbcr_cbcr", False):
            order.extend(["Cb", "Cr"])
        if self.use.get("opponent", False):
            order.extend(["O1", "O2"])
        if self.use.get("chroma_rg", False):
            order.extend(["r", "g"])
        if self.use.get("hsv_s", False):
            order.append("S")
        self.order: list[str] = order

    @property
    def num_channels(self) -> int:
        return len(self.order)

    @property
    def channel_names(self) -> list[str]:
        return list(self.order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and (x.ndim != 4 or x.shape[1] != 3):
            raise ValueError(f"Expected input of shape (B, 3, H, W), got {tuple(x.shape)}")

        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        maps: list[torch.Tensor] = []

        if self.use.get("yuv_uv", False):
            maps.append((x * self.yuv_U).sum(dim=1, keepdim=True))
            maps.append((x * self.yuv_V).sum(dim=1, keepdim=True))

        if self.use.get("ycbcr_cbcr", False):
            maps.append((x * self.ycbcr_Cb).sum(dim=1, keepdim=True))
            maps.append((x * self.ycbcr_Cr).sum(dim=1, keepdim=True))

        if self.use.get("opponent", False):
            maps.append((x * self.opp_O1).sum(dim=1, keepdim=True))
            maps.append((x * self.opp_O2).sum(dim=1, keepdim=True))

        if self.use.get("chroma_rg", False):
            denom = (r + g + b).clamp_min(self.eps)
            maps.append(r / denom)
            maps.append(g / denom)

        if self.use.get("hsv_s", False):
            mx = torch.maximum(r, torch.maximum(g, b))
            mn = torch.minimum(r, torch.minimum(g, b))
            sat = (mx - mn) / mx.clamp_min(self.eps)
            maps.append(sat)

        if not maps:
            return x.new_zeros((x.shape[0], 0, x.shape[2], x.shape[3]))
        return torch.cat(maps, dim=1)

    def extract_named(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return a mapping from prior channel name to its ``(B, 1, H, W)`` tensor."""
        stack = self.forward(x)
        return {name: stack[:, idx : idx + 1] for idx, name in enumerate(self.order)}
