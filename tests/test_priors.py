"""Mathematical and numerical invariance tests for Multinex analytic prior extractors."""

from __future__ import annotations

import math

import pytest
import torch

from multinex_studio.core.priors import ChrominanceExtractor, IlluminationExtractor


def test_illumination_extractor_exact_equations() -> None:
    ext = IlluminationExtractor()  # All 6 priors enabled
    assert ext.num_channels == 6
    assert ext.channel_names == ["mean", "rec709", "vmax", "lightness", "ycgco", "l2norm"]

    # Constant RGB pixel (0.2, 0.5, 0.8)
    r, g, b = 0.2, 0.5, 0.8
    x = torch.tensor([r, g, b], dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 4, 4)
    named = ext.extract_named(x)

    assert torch.allclose(named["mean"], torch.full((1, 1, 4, 4), (r + g + b) / 3.0), atol=1e-6)
    assert torch.allclose(
        named["rec709"],
        torch.full((1, 1, 4, 4), 0.2126 * r + 0.7152 * g + 0.0722 * b),
        atol=1e-6,
    )
    assert torch.allclose(named["vmax"], torch.full((1, 1, 4, 4), max(r, g, b)), atol=1e-6)
    assert torch.allclose(
        named["lightness"],
        torch.full((1, 1, 4, 4), 0.5 * (max(r, g, b) + min(r, g, b))),
        atol=1e-6,
    )
    assert torch.allclose(
        named["ycgco"],
        torch.full((1, 1, 4, 4), 0.25 * r + 0.5 * g + 0.25 * b),
        atol=1e-6,
    )
    assert torch.allclose(
        named["l2norm"],
        torch.full((1, 1, 4, 4), math.sqrt(r * r + g * g + b * b + 1e-6)),
        atol=1e-5,
    )


def test_chrominance_extractor_invariance_and_stability() -> None:
    ext = ChrominanceExtractor()  # All 5 families -> 9 channels
    assert ext.num_channels == 9
    assert ext.channel_names == ["U", "V", "Cb", "Cr", "O1", "O2", "r", "g", "S"]

    # Pure black image must never produce NaN or Inf
    black = torch.zeros(1, 3, 8, 8)
    out_black = ext(black)
    assert torch.isfinite(out_black).all()

    # Scale invariance of normalized chromaticity (r, g) and HSV saturation (S)
    x1 = torch.tensor([0.2, 0.4, 0.1]).view(1, 3, 1, 1).expand(1, 3, 4, 4)
    x2 = x1 * 0.25  # 4x darker, identical chromaticity
    n1 = ext.extract_named(x1)
    n2 = ext.extract_named(x2)

    assert torch.allclose(n1["r"], n2["r"], atol=1e-5)
    assert torch.allclose(n1["g"], n2["g"], atol=1e-5)
    assert torch.allclose(n1["S"], n2["S"], atol=1e-5)


def test_invalid_input_shape_raises() -> None:
    ext = IlluminationExtractor()
    with pytest.raises(ValueError):
        ext(torch.zeros(1, 4, 8, 8))
