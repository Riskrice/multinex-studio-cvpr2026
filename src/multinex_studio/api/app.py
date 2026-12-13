"""Hardened FastAPI Application powering the Apple-grade Multinex Studio Web App.

Production hardening:
  - Enforces 20 MB upload ceiling & Pillow 40M-pixel decompression-bomb guard
  - Strictly validates ``max_side`` [64, 2048] and ``strength`` [0.0, 1.5]
  - Offloads CPU PyTorch/ONNX inference to AnyIO worker threads guarded by a concurrency Semaphore
  - Encodes trace/baseline preview maps as WebP (q=90) to reduce JSON payload size ~6x
  - Restricts CORS origins via ``MULTINEX_CORS_ORIGINS`` (safe localhost defaults)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from functools import lru_cache
from typing import Any

import anyio
import matplotlib

matplotlib.use("Agg")
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from multinex_studio.baselines.classical import CLASSICAL_BASELINES, run_baseline
from multinex_studio.core.checkpoints import CHECKPOINT_REGISTRY, REPO_ROOT
from multinex_studio.metrics.quality import evaluate_enhancement
from multinex_studio.pipeline.engine import MultinexEngine, load_rgb_image

# Security & resource guardrails
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB upload cap
MIN_MAX_SIDE = 64
MAX_MAX_SIDE = 2048
Image.MAX_IMAGE_PIXELS = 40_000_000  # Prevent PNG decompression bombs

WEB_DIR = REPO_ROOT / "web"
SAMPLES_DIR = REPO_ROOT / "assets" / "samples"
REPORTS_DIR = REPO_ROOT / "reports"

_DEFAULT_ORIGINS = "http://127.0.0.1:8000,http://localhost:8000"
_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("MULTINEX_CORS_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if o.strip()
]

_INFERENCE_SEMAPHORE = asyncio.Semaphore(2)

app = FastAPI(
    title="Multinex Studio API",
    description="CVPR 2026 Multi-Prior Retinex Low-Light Image Enhancement Engine",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=6)
def get_engine(checkpoint_key: str) -> MultinexEngine:
    return MultinexEngine(checkpoint_key=checkpoint_key, device="cpu", auto_download=True)


def _rgb_to_data_url(rgb: np.ndarray, fmt: str = "PNG", quality: int = 90) -> str:
    u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    buf = io.BytesIO()
    fmt_u = fmt.upper()
    if fmt_u == "WEBP":
        img.save(buf, format="WEBP", quality=quality, method=4)
        mime = "image/webp"
    elif fmt_u == "JPEG":
        img.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _gray_to_colormap_data_url(gray: np.ndarray, cmap_name: str = "inferno") -> str:
    g = np.clip(np.asarray(gray, dtype=np.float32), 0.0, 1.0)
    if cmap_name == "gray":
        rgb = np.stack([g, g, g], axis=-1)
    else:
        cmap = matplotlib.colormaps[cmap_name]
        rgb = cmap(g)[:, :, :3].astype(np.float32)
    return _rgb_to_data_url(rgb, fmt="WEBP", quality=90)


def _load_sample_manifest() -> list[dict[str, Any]]:
    manifest = SAMPLES_DIR / "manifest.json"
    if not manifest.exists():
        return []
    return json.loads(manifest.read_text(encoding="utf-8"))


def _resize_max_side(rgb: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w, _ = rgb.shape
    if max(h, w) <= max_side:
        return rgb
    scale = max_side / float(max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    pil = Image.fromarray(np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8))
    pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0


def _run_enhancement_sync(
    rgb: np.ndarray,
    reference_rgb: np.ndarray | None,
    model: str,
    backend: str,
    strength: float,
    self_ensemble: bool,
    include_trace: bool,
    include_baselines: bool,
) -> dict[str, Any]:
    engine = get_engine(model)
    trace_payload: dict[str, Any] | None = None

    if include_trace and backend == "pytorch" and not self_ensemble:
        inspection = engine.inspect(rgb, strength=strength, reference_rgb=reference_rgb)
        res = inspection.result
        trace_payload = {
            "illum_priors": {
                name: _gray_to_colormap_data_url(arr, cmap_name="gray")
                for name, arr in inspection.illum_priors.items()
            },
            "chroma_priors": {
                name: _gray_to_colormap_data_url(
                    arr,
                    cmap_name="coolwarm" if name in ("Cb", "Cr", "U", "V", "O1", "O2") else "magma",
                )
                for name, arr in inspection.chroma_priors.items()
            },
            "illum_attention": (
                _gray_to_colormap_data_url(inspection.illum_attention, cmap_name="inferno")
                if inspection.illum_attention is not None
                else None
            ),
            "chroma_attention": (
                _gray_to_colormap_data_url(inspection.chroma_attention, cmap_name="viridis")
                if inspection.chroma_attention is not None
                else None
            ),
            "luma_hat": _gray_to_colormap_data_url(inspection.luma_hat, cmap_name="inferno"),
            "chroma_hat": _rgb_to_data_url(inspection.chroma_hat, fmt="WEBP", quality=90),
            "retinex_delta": _rgb_to_data_url(inspection.retinex_delta, fmt="WEBP", quality=90),
        }
    else:
        res = engine.enhance(
            rgb,
            backend=backend,  # type: ignore[arg-type]
            strength=strength,
            self_ensemble=self_ensemble,
            reference_rgb=reference_rgb,
        )

    baselines_payload: dict[str, Any] | None = None
    if include_baselines:
        baselines_payload = {}
        for b_name in CLASSICAL_BASELINES:
            t0 = time.perf_counter()
            b_rgb = run_baseline(b_name, rgb)
            b_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            b_metrics = evaluate_enhancement(
                rgb, b_rgb, reference_rgb=reference_rgb, include_niqe=(reference_rgb is None)
            )
            baselines_payload[b_name] = {
                "image": _rgb_to_data_url(b_rgb, fmt="WEBP", quality=90),
                "latency_ms": b_ms,
                "metrics": b_metrics.to_dict(),
            }

    return {
        "model": {
            "key": engine.spec.key,
            "display_name": engine.spec.display_name,
            "variant": engine.spec.variant,
            "params_count": res.params_count,
            "backend": res.backend,
            "tiled": res.tiled,
            "self_ensemble": self_ensemble,
            "latency_ms": res.latency_ms,
        },
        "resolution": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])},
        "has_reference": reference_rgb is not None,
        "input_image": _rgb_to_data_url(rgb, fmt="PNG"),
        "enhanced_image": _rgb_to_data_url(res.enhanced_rgb, fmt="PNG"),
        "reference_image": (
            _rgb_to_data_url(reference_rgb, fmt="WEBP", quality=92)
            if reference_rgb is not None
            else None
        ),
        "metrics": res.metrics.to_dict(),
        "input_histogram": res.input_histogram,
        "output_histogram": res.output_histogram,
        "trace": trace_payload,
        "baselines": baselines_payload,
    }


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "paper": "Multinex: Lightweight Low-Light Image Enhancement via Multi-prior Retinex (CVPR 2026)",
        "arxiv": "2604.10359",
        "limits": {
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_side": MAX_MAX_SIDE,
        },
        "models": [
            {
                "key": spec.key,
                "display_name": spec.display_name,
                "variant": spec.variant,
                "dataset": spec.dataset,
                "params": spec.approx_params,
                "description": spec.description,
                "cached": spec.local_path.exists(),
            }
            for spec in CHECKPOINT_REGISTRY.values()
        ],
    }


@app.get("/api/samples")
def api_samples() -> dict[str, Any]:
    return {"samples": _load_sample_manifest()}


@app.get("/api/samples/{sample_id}/{kind}")
def api_sample_image(sample_id: str, kind: str) -> FileResponse:
    if kind not in ("input", "reference"):
        raise HTTPException(status_code=400, detail="kind must be 'input' or 'reference'")
    for item in _load_sample_manifest():
        if item["id"] == sample_id:
            rel = item.get(f"{kind}_file")
            if not rel:
                raise HTTPException(status_code=404, detail="File not available for this sample")
            path = (SAMPLES_DIR / rel).resolve()
            if not str(path).startswith(str(SAMPLES_DIR.resolve())) or not path.exists():
                raise HTTPException(status_code=404, detail="Sample file missing on disk")
            return FileResponse(path)
    raise HTTPException(status_code=404, detail=f"Sample {sample_id!r} not found")


@app.get("/api/benchmarks")
def api_benchmarks() -> JSONResponse:
    bench_file = REPORTS_DIR / "benchmark_results.json"
    if not bench_file.exists():
        return JSONResponse({"available": False, "message": "Run scripts/run_benchmarks.py first."})
    data = json.loads(bench_file.read_text(encoding="utf-8"))
    colab_file = REPORTS_DIR / "colab_gpu_results.json"
    if colab_file.exists():
        data["colab_gpu"] = json.loads(colab_file.read_text(encoding="utf-8"))
    return JSONResponse({"available": True, **data})


@app.get("/api/reports/{filename}")
def api_report_asset(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (REPORTS_DIR / filename).resolve()
    if not str(path).startswith(str(REPORTS_DIR.resolve())) or not path.exists():
        raise HTTPException(status_code=404, detail="Report asset not found")
    return FileResponse(path)


@app.post("/api/enhance")
async def api_enhance(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    model: str = Form(default="multinex_lolv1"),
    backend: str = Form(default="pytorch"),
    strength: float = Form(default=1.0),
    self_ensemble: bool = Form(default=False),
    include_trace: bool = Form(default=True),
    include_baselines: bool = Form(default=False),
    max_side: int = Form(default=1024),
) -> dict[str, Any]:
    if model not in CHECKPOINT_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown model key {model!r}")
    if backend not in ("pytorch", "onnx"):
        raise HTTPException(status_code=400, detail="backend must be 'pytorch' or 'onnx'")
    if not (MIN_MAX_SIDE <= max_side <= MAX_MAX_SIDE):
        raise HTTPException(
            status_code=422,
            detail=f"max_side must be between {MIN_MAX_SIDE} and {MAX_MAX_SIDE}",
        )
    if not (0.0 <= strength <= 1.5):
        raise HTTPException(status_code=422, detail="strength must be between 0.0 and 1.5")

    reference_rgb: np.ndarray | None = None

    if file is not None:
        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
            )
        try:
            pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
        rgb = np.asarray(pil, dtype=np.float32) / 255.0
    elif sample_id:
        match = next((s for s in _load_sample_manifest() if s["id"] == sample_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Sample {sample_id!r} not found")
        rgb = load_rgb_image(SAMPLES_DIR / match["input_file"])
        if match.get("reference_file"):
            ref_path = SAMPLES_DIR / match["reference_file"]
            if ref_path.exists():
                reference_rgb = load_rgb_image(ref_path)
    else:
        raise HTTPException(status_code=400, detail="Provide either an image file or sample_id")

    rgb = _resize_max_side(rgb, max_side=max_side)
    if reference_rgb is not None:
        reference_rgb = _resize_max_side(reference_rgb, max_side=max_side)

    async with _INFERENCE_SEMAPHORE:
        return await anyio.to_thread.run_sync(
            _run_enhancement_sync,
            rgb,
            reference_rgb,
            model,
            backend,
            strength,
            self_ensemble,
            include_trace,
            include_baselines,
        )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index = WEB_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Web UI not found at web/index.html")
    return FileResponse(index)
