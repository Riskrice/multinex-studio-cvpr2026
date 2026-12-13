"""Tests for ONNX numerical parity and seamless Hann-window 4K tiled inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from multinex_studio.pipeline.engine import MultinexEngine
from multinex_studio.pipeline.onnx_runtime import benchmark_pytorch_vs_onnx, export_to_onnx


def test_onnx_export_and_numerical_parity(tmp_path: Path) -> None:
    engine = MultinexEngine("nano_noref", device="cpu", auto_download=True)
    onnx_file = export_to_onnx(engine.model, tmp_path / "nano_test.onnx")
    bench = benchmark_pytorch_vs_onnx(
        engine.model,
        onnx_file,
        model_name="Multinex-Nano",
        resolution=(128, 128),
        warmup=1,
        runs=2,
    )
    assert bench.max_abs_diff < 1e-4
    assert bench.onnx_ms > 0.0


def test_tiled_inference_matches_full_inference() -> None:
    engine = MultinexEngine("nano_noref", device="cpu", auto_download=True)
    rng = np.random.default_rng(7)
    img = rng.uniform(0.02, 0.25, size=(160, 192, 3)).astype(np.float32)

    full = engine.enhance(img, backend="pytorch", use_tiling=False).enhanced_rgb
    tiled = engine.enhance(
        img, backend="pytorch", use_tiling=True, tile_size=96, overlap=32
    ).enhanced_rgb

    assert tiled.shape == full.shape
    # Hann-window overlap blending produces smooth transitions close to full pass
    mean_diff = float(np.mean(np.abs(full - tiled)))
    assert mean_diff < 0.03
