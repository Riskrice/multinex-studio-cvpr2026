"""Image Quality Metrics & Perceptual Analysis Suite.

Provides both Full-Reference (PSNR, SSIM, CIEDE2000, MAE) and No-Reference
(LOE, Shannon Entropy, RMS Contrast, Hasler-Süsstrunk Colorfulness, Mean Luminance,
Highlight Clipping Ratio) quality evaluators plus fast RGB histogram extraction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from multinex_studio.metrics.niqe import compute_niqe


def _to_float01(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _luma(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]


def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB, higher is better)."""
    p = _to_float01(pred)
    t = _to_float01(target)
    mse = float(np.mean((p - t) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(peak_signal_noise_ratio(t, p, data_range=1.0))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """Structural Similarity Index Measure in [0, 1] (higher is better)."""
    p = _to_float01(pred)
    t = _to_float01(target)
    min_dim = min(p.shape[0], p.shape[1])
    win_size = min(7, min_dim if min_dim % 2 == 1 else max(3, min_dim - 1))
    return float(
        structural_similarity(t, p, data_range=1.0, channel_axis=2, win_size=win_size)
    )


def compute_delta_e2000(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean perceptual color error CIEDE2000 in CIE LAB space (lower is better)."""
    p_lab = rgb2lab(_to_float01(pred))
    t_lab = rgb2lab(_to_float01(target))
    return float(np.mean(deltaE_ciede2000(t_lab, p_lab)))


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean Absolute Error in [0, 1] (lower is better)."""
    return float(np.mean(np.abs(_to_float01(pred) - _to_float01(target))))


def compute_entropy(img: np.ndarray) -> float:
    """Shannon entropy (bits) of image luminance (higher indicates richer detail)."""
    luma_u8 = np.clip(np.round(_luma(_to_float01(img)) * 255.0), 0, 255).astype(np.uint8)
    hist = np.bincount(luma_u8.ravel(), minlength=256).astype(np.float64)
    probs = hist / max(hist.sum(), 1.0)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_rms_contrast(img: np.ndarray) -> float:
    """Standard deviation of Rec.709 luminance (RMS contrast)."""
    return float(np.std(_luma(_to_float01(img))))


def compute_colorfulness(img: np.ndarray) -> float:
    """Hasler & Süsstrunk (2003) perceptual colorfulness metric."""
    arr = _to_float01(img) * 255.0
    rg = arr[:, :, 0] - arr[:, :, 1]
    yb = 0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]
    std_root = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
    mean_root = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    return float(std_root + 0.3 * mean_root)


def compute_loe(original: np.ndarray, enhanced: np.ndarray, sample_size: int = 50) -> float:
    """Lightness Order Error (Wang et al., IEEE TIP 2013) — lower preserves naturalness."""
    orig = _to_float01(original)
    enh = _to_float01(enhanced)
    l_orig = np.max(orig, axis=2)
    l_enh = np.max(enh, axis=2)

    # Subsample uniformly to keep O(N^2) comparison sub-millisecond
    h, w = l_orig.shape
    ds_h = min(sample_size, h)
    ds_w = min(sample_size, w)
    l_o = cv2.resize(l_orig, (ds_w, ds_h), interpolation=cv2.INTER_AREA).ravel()
    l_e = cv2.resize(l_enh, (ds_w, ds_h), interpolation=cv2.INTER_AREA).ravel()

    # Relative lightness order matrices
    ord_o = l_o[:, None] >= l_o[None, :]
    ord_e = l_e[:, None] >= l_e[None, :]
    rd = np.sum(ord_o ^ ord_e, axis=1)
    return float(np.mean(rd))


def compute_mean_luminance(img: np.ndarray) -> float:
    """Mean Rec.709 luminance in [0, 1]."""
    return float(np.mean(_luma(_to_float01(img))))


def compute_clipped_ratio(img: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of pixels clipped at highlights (lower avoids blown-out whites)."""
    arr = _to_float01(img)
    return float(np.mean(np.max(arr, axis=2) >= threshold))


def compute_rgb_histogram(img: np.ndarray, bins: int = 64) -> dict[str, list[float]]:
    """Normalized R, G, B, and Luma histograms for interactive visualization."""
    arr = _to_float01(img)
    luma = _luma(arr)
    result: dict[str, list[float]] = {}
    for name, channel in (
        ("r", arr[:, :, 0]),
        ("g", arr[:, :, 1]),
        ("b", arr[:, :, 2]),
        ("luma", luma),
    ):
        counts, _ = np.histogram(channel, bins=bins, range=(0.0, 1.0))
        norm = counts.astype(np.float64) / max(float(counts.max()), 1.0)
        result[name] = [round(float(v), 4) for v in norm]
    return result


@dataclass
class QualityMetrics:
    mean_luminance: float
    luminance_gain: float
    entropy: float
    rms_contrast: float
    colorfulness: float
    loe: float
    clipped_ratio: float
    niqe: float | None = None
    psnr: float | None = None
    ssim: float | None = None
    delta_e2000: float | None = None
    mae: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            k: (
                round(v, 4)
                if isinstance(v, float) and np.isfinite(v)
                else None
                if isinstance(v, float)
                else v
            )
            for k, v in asdict(self).items()
        }


def evaluate_enhancement(
    input_rgb: np.ndarray,
    enhanced_rgb: np.ndarray,
    reference_rgb: np.ndarray | None = None,
    include_niqe: bool = True,
) -> QualityMetrics:
    """Compute comprehensive no-reference and (optional) full-reference metrics."""
    in_f = _to_float01(input_rgb)
    en_f = _to_float01(enhanced_rgb)

    in_luma = compute_mean_luminance(in_f)
    en_luma = compute_mean_luminance(en_f)
    gain = en_luma / max(in_luma, 1e-4)

    niqe_val: float | None = None
    if include_niqe:
        try:
            val = compute_niqe(en_f)
            if np.isfinite(val):
                niqe_val = val
        except Exception:
            niqe_val = None

    psnr = ssim = de00 = mae = None
    if reference_rgb is not None:
        ref_f = _to_float01(reference_rgb)
        psnr = compute_psnr(en_f, ref_f)
        ssim = compute_ssim(en_f, ref_f)
        de00 = compute_delta_e2000(en_f, ref_f)
        mae = compute_mae(en_f, ref_f)

    return QualityMetrics(
        mean_luminance=en_luma,
        luminance_gain=gain,
        entropy=compute_entropy(en_f),
        rms_contrast=compute_rms_contrast(en_f),
        colorfulness=compute_colorfulness(en_f),
        loe=compute_loe(in_f, en_f),
        clipped_ratio=compute_clipped_ratio(en_f),
        niqe=niqe_val,
        psnr=psnr,
        ssim=ssim,
        delta_e2000=de00,
        mae=mae,
    )
