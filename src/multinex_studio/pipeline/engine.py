"""High-level Inference Engine with 4K Hann-Window Tiling & Scientific Trace Inspection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image

from multinex_studio.core.checkpoints import CHECKPOINT_REGISTRY, WEIGHTS_DIR, load_pretrained
from multinex_studio.metrics.quality import (
    QualityMetrics,
    compute_rgb_histogram,
    evaluate_enhancement,
)
from multinex_studio.pipeline.onnx_runtime import OnnxMultinexSession, export_to_onnx

BackendKind = Literal["pytorch", "onnx"]


def load_rgb_image(path: Path | str, max_side: int | None = None) -> np.ndarray:
    """Load an image as float32 RGB in ``[0, 1]``."""
    img = Image.open(path).convert("RGB")
    if max_side is not None and max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        new_size = (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return (np.asarray(img, dtype=np.float32) / 255.0).clip(0.0, 1.0)


def save_rgb_image(rgb: np.ndarray, path: Path | str) -> Path:
    """Save a float32 ``[0, 1]`` RGB image to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(out)
    return out


def _normalize_vis_map(arr: np.ndarray, signed: bool = False) -> np.ndarray:
    """Normalize a 2D/3D tensor map to float32 ``[0, 1]`` for clean visualization."""
    a = np.asarray(arr, dtype=np.float32)
    if signed:
        lim = max(float(np.percentile(np.abs(a), 99.0)), 1e-5)
        return np.clip(0.5 + 0.5 * (a / lim), 0.0, 1.0)
    lo = float(np.percentile(a, 1.0))
    hi = float(np.percentile(a, 99.5))
    if hi - lo < 1e-6:
        return np.clip(a, 0.0, 1.0)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def _hann_weight_2d(h: int, w: int) -> np.ndarray:
    """2D raised-cosine Hann blending window for seamless tiled 4K reconstruction."""
    wy = np.hanning(h + 2)[1:-1].astype(np.float32) if h > 1 else np.ones(1, dtype=np.float32)
    wx = np.hanning(w + 2)[1:-1].astype(np.float32) if w > 1 else np.ones(1, dtype=np.float32)
    window = np.outer(wy, wx)
    return np.maximum(window, 1e-3)[:, :, None]


@dataclass
class EnhancementResult:
    enhanced_rgb: np.ndarray
    latency_ms: float
    backend: BackendKind
    checkpoint_key: str
    params_count: int
    tiled: bool
    metrics: QualityMetrics
    input_histogram: dict[str, list[float]]
    output_histogram: dict[str, list[float]]


@dataclass
class InspectionResult:
    result: EnhancementResult
    illum_priors: dict[str, np.ndarray]
    chroma_priors: dict[str, np.ndarray]
    illum_attention: np.ndarray | None
    chroma_attention: np.ndarray | None
    luma_hat: np.ndarray
    chroma_hat: np.ndarray
    retinex_delta: np.ndarray


class MultinexEngine:
    """Production inference engine supporting PyTorch, ONNX Runtime, and 4K Tiling."""

    def __init__(
        self,
        checkpoint_key: str = "multinex_noref",
        device: str = "cpu",
        auto_download: bool = True,
    ) -> None:
        self.checkpoint_key = checkpoint_key
        self.device = torch.device(device)
        self.model, self.spec = load_pretrained(
            checkpoint_key, device=device, auto_download=auto_download
        )
        self._onnx_session: OnnxMultinexSession | None = None

    @property
    def params_count(self) -> int:
        return self.model.param_count()

    @property
    def onnx_path(self) -> Path:
        return WEIGHTS_DIR / f"{self.checkpoint_key}.onnx"

    def ensure_onnx_session(self) -> OnnxMultinexSession:
        if self._onnx_session is None:
            if not self.onnx_path.exists():
                export_to_onnx(self.model, self.onnx_path)
            self._onnx_session = OnnxMultinexSession(self.onnx_path)
        return self._onnx_session

    def _run_patch(self, patch_rgb: np.ndarray, backend: BackendKind) -> np.ndarray:
        nchw = np.transpose(patch_rgb, (2, 0, 1))[None, ...].astype(np.float32)
        if backend == "onnx":
            session = self.ensure_onnx_session()
            out_nchw = session.run_nchw(nchw)
        else:
            with torch.no_grad():
                tensor = torch.from_numpy(nchw).to(self.device)
                out_nchw = self.model(tensor).cpu().numpy()
        return np.clip(np.transpose(out_nchw[0], (1, 2, 0)), 0.0, 1.0)

    def _run_tiled(
        self,
        rgb: np.ndarray,
        backend: BackendKind,
        tile_size: int = 512,
        overlap: int = 48,
    ) -> np.ndarray:
        """Memory-safe tiled inference with Hann-window overlap blending for 4K+ images."""
        h, w, _ = rgb.shape
        if h <= tile_size and w <= tile_size:
            return self._run_patch(rgb, backend)

        stride = max(1, tile_size - overlap)
        ys = list(range(0, max(1, h - tile_size + 1), stride))
        if ys[-1] + tile_size < h:
            ys.append(max(0, h - tile_size))
        xs = list(range(0, max(1, w - tile_size + 1), stride))
        if xs[-1] + tile_size < w:
            xs.append(max(0, w - tile_size))

        accum = np.zeros((h, w, 3), dtype=np.float32)
        weights = np.zeros((h, w, 1), dtype=np.float32)

        for y0 in ys:
            y1 = min(h, y0 + tile_size)
            for x0 in xs:
                x1 = min(w, x0 + tile_size)
                tile = rgb[y0:y1, x0:x1, :]
                pred = self._run_patch(tile, backend)
                win = _hann_weight_2d(y1 - y0, x1 - x0)
                accum[y0:y1, x0:x1, :] += pred * win
                weights[y0:y1, x0:x1, :] += win

        return np.clip(accum / np.maximum(weights, 1e-6), 0.0, 1.0)

    def _run_single(
        self,
        rgb: np.ndarray,
        backend: BackendKind,
        should_tile: bool,
        tile_size: int,
        overlap: int,
    ) -> np.ndarray:
        if should_tile:
            return self._run_tiled(rgb, backend=backend, tile_size=tile_size, overlap=overlap)
        return self._run_patch(rgb, backend=backend)

    def _run_self_ensemble(
        self,
        rgb: np.ndarray,
        backend: BackendKind,
        should_tile: bool,
        tile_size: int,
        overlap: int,
    ) -> np.ndarray:
        """8x Dihedral Geometric Self-Ensemble (TTA) matching the CVPR 2026 protocol."""
        accum = np.zeros_like(rgb, dtype=np.float32)
        for hflip in (False, True):
            for vflip in (False, True):
                for rot in (False, True):
                    aug = rgb
                    if hflip:
                        aug = aug[:, ::-1, :]
                    if vflip:
                        aug = aug[::-1, :, :]
                    if rot:
                        aug = np.rot90(aug, k=1, axes=(0, 1))
                    aug = np.ascontiguousarray(aug)

                    pred = self._run_single(aug, backend, should_tile, tile_size, overlap)

                    if rot:
                        pred = np.rot90(pred, k=3, axes=(0, 1))
                    if vflip:
                        pred = pred[::-1, :, :]
                    if hflip:
                        pred = pred[:, ::-1, :]
                    accum += pred
        return np.clip(accum / 8.0, 0.0, 1.0)

    def enhance(
        self,
        rgb: np.ndarray,
        backend: BackendKind = "pytorch",
        strength: float = 1.0,
        use_tiling: bool | None = None,
        tile_size: int = 512,
        overlap: int = 48,
        self_ensemble: bool = False,
        reference_rgb: np.ndarray | None = None,
    ) -> EnhancementResult:
        """Enhance a low-light float32 ``[0, 1]`` RGB image."""
        arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        h, w, _ = arr.shape
        should_tile = (
            use_tiling
            if use_tiling is not None
            else (h > tile_size or w > tile_size)
        )

        t0 = time.perf_counter()
        raw_out = (
            self._run_self_ensemble(arr, backend, should_tile, tile_size, overlap)
            if self_ensemble
            else self._run_single(arr, backend, should_tile, tile_size, overlap)
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        alpha = float(np.clip(strength, 0.0, 1.5))
        enhanced = np.clip(arr + alpha * (raw_out - arr), 0.0, 1.0)

        metrics = evaluate_enhancement(arr, enhanced, reference_rgb=reference_rgb)
        return EnhancementResult(
            enhanced_rgb=enhanced,
            latency_ms=round(latency_ms, 2),
            backend=backend,
            checkpoint_key=self.checkpoint_key,
            params_count=self.params_count,
            tiled=should_tile,
            metrics=metrics,
            input_histogram=compute_rgb_histogram(arr),
            output_histogram=compute_rgb_histogram(enhanced),
        )

    def inspect(
        self,
        rgb: np.ndarray,
        strength: float = 1.0,
        reference_rgb: np.ndarray | None = None,
    ) -> InspectionResult:
        """Run full PyTorch forward pass with scientific Retinex & multi-prior trace."""
        arr = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))[None, ...]).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            trace = self.model.forward_with_trace(tensor)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_out = np.clip(np.transpose(trace.output[0].cpu().numpy(), (1, 2, 0)), 0.0, 1.0)
        alpha = float(np.clip(strength, 0.0, 1.5))
        enhanced = np.clip(arr + alpha * (raw_out - arr), 0.0, 1.0)

        illum_priors = {
            name: _normalize_vis_map(t[0, 0].cpu().numpy(), signed=False)
            for name, t in trace.illum_priors.items()
        }
        chroma_priors = {
            name: _normalize_vis_map(
                t[0, 0].cpu().numpy(), signed=(name in ("Cb", "Cr", "U", "V", "O1", "O2"))
            )
            for name, t in trace.chroma_priors.items()
        }
        illum_attn = (
            _normalize_vis_map(trace.illum_attn_map[0, 0].cpu().numpy(), signed=False)
            if trace.illum_attn_map is not None
            else None
        )
        chroma_attn = (
            _normalize_vis_map(trace.chroma_attn_map[0, 0].cpu().numpy(), signed=False)
            if trace.chroma_attn_map is not None
            else None
        )
        luma_hat = _normalize_vis_map(trace.luma_hat[0, 0].cpu().numpy(), signed=False)
        chroma_hat = _normalize_vis_map(
            np.transpose(trace.chroma_hat[0].cpu().numpy(), (1, 2, 0)), signed=True
        )
        retinex_delta = _normalize_vis_map(
            np.transpose(trace.retinex_delta[0].cpu().numpy(), (1, 2, 0)), signed=False
        )

        metrics = evaluate_enhancement(arr, enhanced, reference_rgb=reference_rgb)
        result = EnhancementResult(
            enhanced_rgb=enhanced,
            latency_ms=round(latency_ms, 2),
            backend="pytorch",
            checkpoint_key=self.checkpoint_key,
            params_count=self.params_count,
            tiled=False,
            metrics=metrics,
            input_histogram=compute_rgb_histogram(arr),
            output_histogram=compute_rgb_histogram(enhanced),
        )
        return InspectionResult(
            result=result,
            illum_priors=illum_priors,
            chroma_priors=chroma_priors,
            illum_attention=illum_attn,
            chroma_attention=chroma_attn,
            luma_hat=luma_hat,
            chroma_hat=chroma_hat,
            retinex_delta=retinex_delta,
        )


def list_available_models() -> list[dict[str, str]]:
    return [
        {
            "key": spec.key,
            "display_name": spec.display_name,
            "variant": spec.variant,
            "dataset": spec.dataset,
            "params": spec.approx_params,
            "description": spec.description,
            "cached": str(spec.local_path.exists()),
        }
        for spec in CHECKPOINT_REGISTRY.values()
    ]
