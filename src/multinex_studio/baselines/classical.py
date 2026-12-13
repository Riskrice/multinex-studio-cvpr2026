"""Classical Low-Light Image Enhancement Baselines.

Provides clean, vectorized implementations of canonical image processing methods
for rigorous benchmarking against Multinex (CVPR 2026):
  1. ``clahe``: Contrast Limited Adaptive Histogram Equalization in CIE LAB space.
  2. ``msrcr``: Multi-Scale Retinex with Color Restoration (Jobson et al., IEEE TIP).
  3. ``lime``:  Low-Light Image Enhancement via Illumination Map Estimation
                (Guo et al., IEEE TIP) with edge-preserving guided refinement.
  4. ``gamma``: Adaptive exposure-aware Gamma Correction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cv2
import numpy as np


def _ensure_float01(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def enhance_clahe(
    rgb: np.ndarray,
    clip_limit: float = 2.8,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance luminance via CLAHE in CIE LAB space while preserving chroma."""
    img = _ensure_float01(rgb)
    u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    out_u8 = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return (out_u8.astype(np.float32) / 255.0).clip(0.0, 1.0)


def enhance_msrcr(
    rgb: np.ndarray,
    sigmas: Sequence[float] = (15.0, 80.0, 250.0),
    alpha: float = 125.0,
    beta: float = 46.0,
    low_clip: float = 0.01,
    high_clip: float = 0.99,
) -> np.ndarray:
    """Multi-Scale Retinex with Color Restoration (MSRCR, Jobson et al.)."""
    img = _ensure_float01(rgb) * 255.0 + 1.0
    msr = np.zeros_like(img, dtype=np.float32)
    weight = 1.0 / len(sigmas)

    for sigma in sigmas:
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        msr += weight * (np.log10(img) - np.log10(np.maximum(blur, 1.0)))

    img_sum = np.sum(img, axis=2, keepdims=True)
    color_restore = beta * (np.log10(alpha * img) - np.log10(np.maximum(img_sum, 1.0)))
    msrcr = msr * color_restore

    # Simplest Color Balance per-channel percentile normalization
    out = np.empty_like(msrcr)
    for c in range(3):
        ch = msrcr[:, :, c]
        lo = np.quantile(ch, low_clip)
        hi = np.quantile(ch, high_clip)
        denom = max(float(hi - lo), 1e-6)
        out[:, :, c] = np.clip((ch - lo) / denom, 0.0, 1.0)
    return out.astype(np.float32)


def _guided_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 15,
    eps: float = 1e-2,
) -> np.ndarray:
    """Fast O(N) edge-preserving Guided Filter (He et al., TPAMI)."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide + mean_b


def enhance_lime(
    rgb: np.ndarray,
    gamma: float = 0.65,
    radius: int = 16,
    eps: float = 0.02,
    min_illum: float = 0.05,
) -> np.ndarray:
    """LIME-inspired Retinex illumination estimation with edge-preserving refinement."""
    img = _ensure_float01(rgb)
    # Initial illumination estimate via Max-RGB prior
    t_init = np.max(img, axis=2)
    # Edge-preserving structural refinement guided by grayscale luminance
    guide = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    t_refined = _guided_filter_gray(guide, t_init, radius=radius, eps=eps)
    t_refined = np.clip(t_refined, min_illum, 1.0)
    t_gamma = np.power(t_refined, gamma)

    # Retinex recovery: R = I / T^gamma
    enhanced = img / t_gamma[:, :, None]
    return np.clip(enhanced, 0.0, 1.0).astype(np.float32)


def enhance_gamma(
    rgb: np.ndarray,
    target_mean: float = 0.45,
    min_gamma: float = 0.28,
    max_gamma: float = 1.0,
) -> np.ndarray:
    """Adaptive exposure-aware Gamma Correction calibrated to target mean luminance."""
    img = _ensure_float01(rgb)
    luma = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    mean_luma = float(np.clip(np.mean(luma), 1e-3, 0.99))
    gamma = float(np.log(target_mean) / np.log(mean_luma))
    gamma = float(np.clip(gamma, min_gamma, max_gamma))
    return np.clip(np.power(np.maximum(img, 1e-6), gamma), 0.0, 1.0).astype(np.float32)


CLASSICAL_BASELINES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "clahe": enhance_clahe,
    "msrcr": enhance_msrcr,
    "lime": enhance_lime,
    "gamma": enhance_gamma,
}


def run_baseline(name: str, rgb: np.ndarray) -> np.ndarray:
    """Run a named classical baseline enhancement method on an RGB image in ``[0, 1]``."""
    key = name.lower()
    if key not in CLASSICAL_BASELINES:
        raise KeyError(
            f"Unknown baseline {name!r}. Available: {list(CLASSICAL_BASELINES)}"
        )
    return CLASSICAL_BASELINES[key](rgb)
