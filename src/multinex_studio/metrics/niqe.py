"""NIQE (Natural Image Quality Evaluator, Mittal et al., IEEE SPL 2013).

Pure NumPy/SciPy implementation using the official CVPR 2026 PRIS reference
parameters (``niqe_pris_params.npz``). Lower NIQE indicates more natural,
artifact-free perceptual quality without requiring a ground-truth reference.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import convolve
from scipy.special import gamma

NIQE_PARAMS_FILE = Path(__file__).resolve().parent / "niqe_pris_params.npz"


@lru_cache(maxsize=1)
def _load_pris_params() -> tuple[np.ndarray, np.ndarray]:
    if not NIQE_PARAMS_FILE.exists():
        raise FileNotFoundError(
            f"NIQE PRIS parameters not found at {NIQE_PARAMS_FILE}. "
            "Run scripts/download_lolv1_eval.py first."
        )
    data = np.load(NIQE_PARAMS_FILE)
    return data["mu_pris_param"].astype(np.float64), data["cov_pris_param"].astype(np.float64)


def _estimate_aggd_param(block: np.ndarray) -> tuple[float, float, float]:
    block = block.astype(np.float64)
    gam = np.arange(0.2, 10.001, 0.001)
    gam_reciprocal = 1.0 / gam
    r_gam = np.square(gamma(gam_reciprocal * 2)) / (
        gamma(gam_reciprocal) * gamma(gam_reciprocal * 3)
    )

    left_std = np.sqrt(np.mean(block[block < 0] ** 2)) if np.any(block < 0) else 0.0
    right_std = np.sqrt(np.mean(block[block > 0] ** 2)) if np.any(block > 0) else 0.0
    gamma_hat = left_std / right_std if right_std > 1e-12 else 1.0
    rhat = (np.mean(np.abs(block)) ** 2) / max(float(np.mean(block**2)), 1e-12)
    rhat_norm = (rhat * (gamma_hat**3 + 1) * (gamma_hat + 1)) / ((gamma_hat**2 + 1) ** 2)
    idx = int(np.argmin((r_gam - rhat_norm) ** 2))
    alpha = float(gam[idx])
    return alpha, float(left_std), float(right_std)


def _compute_block_features(block: np.ndarray) -> np.ndarray:
    feat = []
    alpha, left_std, right_std = _estimate_aggd_param(block)
    feat.extend([alpha, 0.5 * (left_std**2 + right_std**2)])

    shifts = ((0, 1), (1, 0), (1, 1), (1, -1))
    for dy, dx in shifts:
        shifted = np.roll(np.roll(block, dy, axis=0), dx, axis=1)
        pair = block * shifted
        a, l_std, r_std = _estimate_aggd_param(pair)
        const = np.sqrt(gamma(1.0 / a)) / np.sqrt(gamma(3.0 / a))
        mean_param = (r_std - l_std) * (gamma(2.0 / a) / gamma(1.0 / a)) * const
        feat.extend([a, mean_param, l_std**2, r_std**2])
    return np.asarray(feat, dtype=np.float64)


def _gaussian_window(size: int = 7, sigma: float = 7.0 / 6.0) -> np.ndarray:
    coords = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-(coords**2) / (2.0 * sigma**2))
    w = np.outer(g, g)
    return w / np.sum(w)


def compute_niqe(rgb: np.ndarray, block_size: int = 96) -> float:
    """Compute NIQE score (lower is better) for an RGB image in ``[0, 1]`` or ``[0, 255]``."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.max() <= 1.5:
        arr = arr * 255.0
    arr = np.clip(arr, 0.0, 255.0)

    # Convert RGB to BT.601 Y channel (matches MATLAB rgb2ycbcr Y scale)
    y = 16.0 + (65.481 * arr[:, :, 0] + 128.553 * arr[:, :, 1] + 24.966 * arr[:, :, 2]) / 255.0
    h, w = y.shape
    if h < block_size * 2 or w < block_size * 2:
        # Gracefully fall back if image is too tiny for 2-scale 96x96 blocks
        block_size = min(block_size, max(32, min(h, w) // 2))

    mu_pris, cov_pris = _load_pris_params()
    win = _gaussian_window(7, 7.0 / 6.0)

    scale_feats = []
    img_cur = y.copy()
    for scale in range(2):
        cur_bs = block_size // (2**scale)
        sh = (img_cur.shape[0] // cur_bs) * cur_bs
        sw = (img_cur.shape[1] // cur_bs) * cur_bs
        if sh < cur_bs or sw < cur_bs:
            return float("nan")
        cropped = img_cur[:sh, :sw]

        mu = convolve(cropped, win, mode="nearest")
        mu_sq = mu * mu
        sigma = np.sqrt(np.maximum(convolve(cropped * cropped, win, mode="nearest") - mu_sq, 0.0))
        mscn = (cropped - mu) / (sigma + 1.0)

        feats = []
        for r in range(0, sh, cur_bs):
            for c in range(0, sw, cur_bs):
                feats.append(_compute_block_features(mscn[r : r + cur_bs, c : c + cur_bs]))
        scale_feats.append(np.asarray(feats, dtype=np.float64))

        if scale == 0:
            img_cur = cv2.resize(
                cropped,
                (max(1, sw // 2), max(1, sh // 2)),
                interpolation=cv2.INTER_CUBIC,
            )

    f0, f1 = scale_feats[0], scale_feats[1]
    n_blocks = min(f0.shape[0], f1.shape[0])
    if n_blocks < 2:
        return float("nan")
    dist_feat = np.hstack([f0[:n_blocks], f1[:n_blocks]])

    mu_dist = np.nanmean(dist_feat, axis=0)
    cov_dist = np.cov(dist_feat, rowvar=False)
    if cov_dist.ndim < 2 or not np.isfinite(cov_dist).all():
        return float("nan")

    avg_cov = 0.5 * (cov_pris + cov_dist)
    invcov = np.linalg.pinv(avg_cov)
    diff = mu_pris.ravel() - mu_dist.ravel()
    quality = math.sqrt(max(0.0, float(diff @ invcov @ diff.T)))
    return float(quality)
