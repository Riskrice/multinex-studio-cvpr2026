"""Tests for classical baselines and full/no-reference image quality metrics."""

from __future__ import annotations

import numpy as np

from multinex_studio.baselines.classical import CLASSICAL_BASELINES, run_baseline
from multinex_studio.metrics.quality import (
    compute_delta_e2000,
    compute_entropy,
    compute_loe,
    compute_psnr,
    compute_rgb_histogram,
    compute_ssim,
    evaluate_enhancement,
)


def _make_dark_gradient(h: int = 96, w: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 0.04 + 0.14 * (xx / w)
    g = 0.03 + 0.12 * (yy / h)
    b = 0.05 + 0.10 * ((xx + yy) / (h + w))
    return np.stack([r, g, b], axis=-1).clip(0.0, 1.0)


def test_all_classical_baselines_brighten_dark_image() -> None:
    dark = _make_dark_gradient()
    for name in CLASSICAL_BASELINES:
        out = run_baseline(name, dark)
        assert out.shape == dark.shape
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
        assert float(out.mean()) > float(dark.mean())


def test_quality_metrics_exact_identities() -> None:
    img = _make_dark_gradient() * 3.5
    img = np.clip(img, 0.0, 1.0)

    assert compute_psnr(img, img) >= 99.0
    assert compute_ssim(img, img) > 0.9999
    assert compute_delta_e2000(img, img) < 1e-4
    assert compute_loe(img, img) == 0.0
    assert compute_entropy(img) > 0.0

    hist = compute_rgb_histogram(img, bins=32)
    assert set(hist.keys()) == {"r", "g", "b", "luma"}
    assert all(len(v) == 32 for v in hist.values())

    report = evaluate_enhancement(img * 0.2, img, reference_rgb=img)
    assert report.psnr is not None and report.psnr >= 99.0
    assert report.luminance_gain > 4.0
