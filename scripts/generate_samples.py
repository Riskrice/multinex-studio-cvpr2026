"""Generate high-detail photographic-style paired low-light benchmark & studio sample scenes.

Creates:
  1. ``assets/samples/`` — 4 rich curated scenes (both low-light input + clean ground-truth
     reference) with realistic physical low-light degradation (non-uniform illumination falloff,
     gamma/exposure attenuation, Poisson-Gaussian sensor shot/read noise, subtle shadow tint).
  2. ``data/train/`` & ``data/val/`` — Paired dataset for testing & verifying the Multinex
     training and fine-tuning pipeline end-to-end on CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage import data as skdata

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "assets" / "samples"
DATA_DIR = REPO_ROOT / "data"


def apply_physical_low_light(
    rgb: np.ndarray,
    exposure_scale: float = 0.14,
    gamma: float = 2.15,
    vignette_strength: float = 0.35,
    shot_noise: float = 0.004,
    read_noise: float = 0.008,
    seed: int = 42,
) -> np.ndarray:
    """Simulate realistic low-light camera capture degradation in linear/sRGB domain."""
    rng = np.random.default_rng(seed)
    img = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    h, w, _ = img.shape

    # Non-uniform illumination field (soft spotlight / vignette falloff)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = (yy / max(h - 1, 1) - 0.45) * 2.0
    nx = (xx / max(w - 1, 1) - 0.5) * 2.0
    radial = np.sqrt(nx * nx + ny * ny)
    illum_field = np.clip(1.0 - vignette_strength * (radial**1.6), 0.35, 1.0)

    # Nonlinear exposure attenuation + slight cool shadow cast
    dark = np.power(np.maximum(img, 1e-6), gamma) * exposure_scale * illum_field[:, :, None]
    tint = np.array([0.96, 0.99, 1.05], dtype=np.float32).reshape(1, 1, 3)
    dark = dark * tint

    # Heteroscedastic Poisson-Gaussian sensor noise
    sigma = np.sqrt(np.maximum(dark, 0.0) * shot_noise + read_noise**2)
    noisy = dark + rng.normal(0.0, 1.0, size=dark.shape).astype(np.float32) * sigma
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def _save(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def _resize_to_width(rgb: np.ndarray, width: int = 640) -> np.ndarray:
    h, w, _ = rgb.shape
    if w == width:
        return rgb
    new_h = max(64, int(round(h * (width / float(w)))))
    return cv2.resize(rgb, (width, new_h), interpolation=cv2.INTER_AREA)


def _fetch_real_lol_sample() -> tuple[np.ndarray, np.ndarray] | None:
    """Optionally fetch real low-light example from the official repo assets if present."""
    return None


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # High-detail real photographs bundled with scikit-image (no synthetic toy drawings!)
    raw_scenes: list[tuple[str, str, str, np.ndarray, dict]] = [
        (
            "chelsea_dim",
            "Cat Portrait · Low-Light",
            "Fine fur detail & amber eye highlights under -2.4 EV ambient exposure.",
            skdata.chelsea().astype(np.float32) / 255.0,
            {"exposure_scale": 0.28, "gamma": 1.55, "vignette_strength": 0.25, "shot_noise": 0.0015, "read_noise": 0.004, "seed": 101},
        ),
        (
            "coffee_night",
            "Espresso Cup · Candlelight",
            "Ceramic specular reflections & warm wood textures in deep evening shadows.",
            skdata.coffee().astype(np.float32) / 255.0,
            {"exposure_scale": 0.26, "gamma": 1.60, "vignette_strength": 0.28, "shot_noise": 0.0015, "read_noise": 0.0035, "seed": 202},
        ),
        (
            "astronaut_shadow",
            "Studio Portrait · Underexposed",
            "Natural skin tone fidelity, visor highlights, and flag chromaticity test.",
            skdata.astronaut().astype(np.float32) / 255.0,
            {"exposure_scale": 0.25, "gamma": 1.60, "vignette_strength": 0.22, "shot_noise": 0.0015, "read_noise": 0.0035, "seed": 303},
        ),
        (
            "rocket_dusk",
            "Launchpad Dusk · Twilight",
            "High dynamic range dusk scene testing sky gradients & highlight retention.",
            skdata.rocket().astype(np.float32) / 255.0,
            {"exposure_scale": 0.30, "gamma": 1.50, "vignette_strength": 0.24, "shot_noise": 0.0012, "read_noise": 0.003, "seed": 404},
        ),
    ]

    manifest: list[dict] = []
    for sid, title, subtitle, gt, params in raw_scenes:
        gt_resized = _resize_to_width(gt, width=640)
        low = apply_physical_low_light(gt_resized, **params)

        in_name = f"{sid}_low.png"
        gt_name = f"{sid}_gt.png"
        _save(low, SAMPLES_DIR / in_name)
        _save(gt_resized, SAMPLES_DIR / gt_name)

        manifest.append(
            {
                "id": sid,
                "title": title,
                "subtitle": subtitle,
                "input_file": in_name,
                "reference_file": gt_name,
                "width": int(gt_resized.shape[1]),
                "height": int(gt_resized.shape[0]),
            }
        )

    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Generated {len(manifest)} studio photographic paired scenes in {SAMPLES_DIR}")

    # Also build paired train/val splits for reproducible training verification
    train_low = DATA_DIR / "train" / "low"
    train_high = DATA_DIR / "train" / "high"
    val_low = DATA_DIR / "val" / "low"
    val_high = DATA_DIR / "val" / "high"

    extra_gt = [
        ("chelsea", skdata.chelsea().astype(np.float32) / 255.0),
        ("coffee", skdata.coffee().astype(np.float32) / 255.0),
        ("astronaut", skdata.astronaut().astype(np.float32) / 255.0),
        ("rocket", skdata.rocket().astype(np.float32) / 255.0),
        ("cat", skdata.cat().astype(np.float32) / 255.0),
        ("hubble", skdata.hubble_deep_field()[:512, :512].astype(np.float32) / 255.0),
    ]

    for idx, (name, gt) in enumerate(extra_gt):
        gt_r = _resize_to_width(gt, width=320)
        for v in range(3):
            low = apply_physical_low_light(
                gt_r,
                exposure_scale=0.11 + 0.04 * v,
                gamma=1.9 + 0.2 * v,
                read_noise=0.006 + 0.002 * v,
                seed=1000 + idx * 10 + v,
            )
            fname = f"{name}_v{v}.png"
            if idx < 4:
                _save(low, train_low / fname)
                _save(gt_r, train_high / fname)
            else:
                _save(low, val_low / fname)
                _save(gt_r, val_high / fname)

    print(f"[OK] Generated paired training & validation datasets in {DATA_DIR}")


if __name__ == "__main__":
    main()
