"""Official LOL-v1 eval15 (Real Camera) Benchmark & Ablation Suite for Multinex (CVPR 2026).

Evaluates Multinex (45K) & Multinex-Nano (0.7K) vs Classical Baselines (CLAHE, MSRCR,
LIME, Adaptive Gamma) across ALL 15 official real-camera paired images in LOL-v1 eval15
(PSNR, SSIM, CIEDE2000, NIQE, Entropy, LOE, CPU Latency), plus ONNX Runtime parity/speedup
and Multi-Prior architectural ablations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from multinex_studio.baselines.classical import CLASSICAL_BASELINES, run_baseline
from multinex_studio.core.checkpoints import REPO_ROOT
from multinex_studio.core.multinex import Multinex, MultinexNano
from multinex_studio.metrics.quality import evaluate_enhancement
from multinex_studio.pipeline.engine import MultinexEngine, load_rgb_image
from multinex_studio.pipeline.onnx_runtime import benchmark_pytorch_vs_onnx, export_to_onnx

LOL_EVAL_DIR = REPO_ROOT / "data" / "LOL-v1" / "eval15"
SAMPLES_DIR = REPO_ROOT / "assets" / "samples"
REPORTS_DIR = REPO_ROOT / "reports"


def _load_eval_pairs() -> tuple[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Prefer official LOL-v1 eval15 (15 real camera pairs); fallback to studio samples."""
    low_dir = LOL_EVAL_DIR / "low"
    high_dir = LOL_EVAL_DIR / "high"
    if low_dir.exists() and high_dir.exists():
        pairs = []
        for lp in sorted(low_dir.glob("*.png")):
            hp = high_dir / lp.name
            if hp.exists():
                pairs.append((f"LOL-v1 #{lp.stem}", load_rgb_image(lp), load_rgb_image(hp)))
        if pairs:
            return f"Official LOL-v1 eval15 ({len(pairs)} real camera pairs)", pairs

    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    pairs = [
        (
            item["title"],
            load_rgb_image(SAMPLES_DIR / item["input_file"]),
            load_rgb_image(SAMPLES_DIR / item["reference_file"]),
        )
        for item in manifest
    ]
    return f"Curated Photographic Suite ({len(pairs)} scenes)", pairs


def _mean_field(records: list[dict[str, float | None]], field: str) -> float:
    vals = [r[field] for r in records if r.get(field) is not None]
    if not vals:
        return 0.0
    return round(float(np.mean(vals)), 4)


def run_comparative_benchmark() -> dict[str, Any]:
    dataset_label, pairs = _load_eval_pairs()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Benchmarking on: {dataset_label}")

    neural_keys = ["multinex_lolv1", "nano_lolv1", "multinex_noref", "nano_noref"]
    engines = {k: MultinexEngine(k, device="cpu", auto_download=True) for k in neural_keys}

    method_records: dict[str, list[dict[str, Any]]] = {}
    visual_rows: list[tuple[str, dict[str, np.ndarray]]] = []
    # Pick 4 representative scenes evenly across eval15 for the visual comparison grid
    vis_indices = set(np.linspace(0, len(pairs) - 1, min(4, len(pairs)), dtype=int).tolist())

    for idx, (title, low, gt) in enumerate(pairs):
        row_imgs: dict[str, np.ndarray] = {"Low-Light Input": low}

        for b_name in CLASSICAL_BASELINES:
            t0 = time.perf_counter()
            out = run_baseline(b_name, low)
            ms = (time.perf_counter() - t0) * 1000.0
            m = evaluate_enhancement(low, out, reference_rgb=gt, include_niqe=True).to_dict()
            m["latency_ms"] = round(ms, 2)
            m["params"] = 0
            method_records.setdefault(b_name.upper(), []).append(m)
            if idx in vis_indices and b_name in ("clahe", "lime", "msrcr"):
                row_imgs[b_name.upper()] = out

        for k, eng in engines.items():
            # Use full-frame pass for LOL-v1 (600x400) so we measure authentic single-pass accuracy
            res = eng.enhance(
                low, backend="pytorch", use_tiling=False, reference_rgb=gt
            )
            m = res.metrics.to_dict()
            m["latency_ms"] = res.latency_ms
            m["params"] = res.params_count
            label = eng.spec.display_name
            method_records.setdefault(label, []).append(m)
            if idx in vis_indices and k in ("multinex_lolv1", "nano_lolv1"):
                row_imgs[label] = res.enhanced_rgb

        if idx in vis_indices:
            row_imgs["Ground Truth"] = gt
            visual_rows.append((title, row_imgs))

    summary_table: list[dict[str, Any]] = []
    for method, recs in method_records.items():
        summary_table.append(
            {
                "method": method,
                "params": int(recs[0]["params"]),
                "psnr": _mean_field(recs, "psnr"),
                "ssim": _mean_field(recs, "ssim"),
                "delta_e2000": _mean_field(recs, "delta_e2000"),
                "niqe": _mean_field(recs, "niqe"),
                "entropy": _mean_field(recs, "entropy"),
                "loe": round(_mean_field(recs, "loe"), 1),
                "latency_ms": round(_mean_field(recs, "latency_ms"), 2),
            }
        )

    summary_table.sort(key=lambda r: r["psnr"], reverse=True)

    # ONNX export & parity benchmark
    onnx_results = []
    for k in ("multinex_lolv1", "nano_lolv1"):
        eng = engines[k]
        onnx_path = export_to_onnx(eng.model, eng.onnx_path)
        bench = benchmark_pytorch_vs_onnx(
            eng.model,
            onnx_path,
            model_name=eng.spec.display_name,
            resolution=(512, 512),
            warmup=1,
            runs=3,
        )
        onnx_results.append(bench.to_dict())

    # Architectural Ablation Matrix
    optimal_illum = {
        "mean": False,
        "rec709": True,
        "vmax": True,
        "lightness": True,
        "ycgco": False,
        "l2norm": True,
    }
    optimal_chroma = {
        "yuv_uv": False,
        "ycbcr_cbcr": True,
        "opponent": False,
        "chroma_rg": True,
        "hsv_s": True,
    }

    ablation_configs = [
        (
            "Full Multinex (45K · Optimal Priors + Attn)",
            {
                "base_channels": 40,
                "width_mult": 2.0,
                "target_params": 45000,
                "illum_mid": 3,
                "chroma_mid": 3,
                "reduction_ratio": 8,
                "per_illum_proj": False,
                "per_chroma_proj": False,
                "use_illum_attn": True,
                "use_chroma_attn": True,
                "illum_flags": optimal_illum,
                "chroma_flags": optimal_chroma,
            },
            Multinex,
        ),
        (
            "No Prior-Guided Attention",
            {
                "base_channels": 24,
                "width_mult": 1.0,
                "illum_mid": 3,
                "chroma_mid": 3,
                "reduction_ratio": 8,
                "per_illum_proj": False,
                "per_chroma_proj": False,
                "use_illum_attn": False,
                "use_chroma_attn": False,
                "illum_flags": optimal_illum,
                "chroma_flags": optimal_chroma,
            },
            Multinex,
        ),
        (
            "Single-Prior Baseline (Rec.709 + S only)",
            {
                "base_channels": 24,
                "width_mult": 1.0,
                "illum_mid": 3,
                "chroma_mid": 3,
                "reduction_ratio": 8,
                "per_illum_proj": False,
                "per_chroma_proj": False,
                "use_illum_attn": True,
                "use_chroma_attn": True,
                "illum_flags": {
                    "mean": False,
                    "rec709": True,
                    "vmax": False,
                    "lightness": False,
                    "ycgco": False,
                    "l2norm": False,
                },
                "chroma_flags": {
                    "yuv_uv": False,
                    "ycbcr_cbcr": False,
                    "opponent": False,
                    "chroma_rg": False,
                    "hsv_s": True,
                },
            },
            Multinex,
        ),
        (
            "All 15 Analytic Priors (6 Illum + 9 Chroma)",
            {
                "base_channels": 24,
                "width_mult": 1.0,
                "illum_mid": 3,
                "chroma_mid": 3,
                "reduction_ratio": 8,
                "per_illum_proj": False,
                "per_chroma_proj": False,
                "use_illum_attn": True,
                "use_chroma_attn": True,
            },
            Multinex,
        ),
        (
            "Multinex-Nano (0.7K Ultra-Micro)",
            {
                "base_channels": 3,
                "width_mult": 1.0,
                "illum_mid": 1,
                "chroma_mid": 1,
                "reduction_ratio": 3,
                "per_illum_proj": False,
                "per_chroma_proj": False,
                "use_illum_attn": True,
                "use_chroma_attn": True,
                "illum_flags": optimal_illum,
                "chroma_flags": optimal_chroma,
            },
            MultinexNano,
        ),
    ]

    dummy = torch.rand(1, 3, 256, 256)
    ablation_table = []
    for name, kwargs, cls in ablation_configs:
        m = cls(**kwargs).eval()
        with torch.no_grad():
            _ = m(dummy)
            t0 = time.perf_counter()
            for _ in range(3):
                _ = m(dummy)
            ms = (time.perf_counter() - t0) * 1000.0 / 3.0
        ablation_table.append(
            {
                "config": name,
                "illum_priors": m.K_L,
                "chroma_priors": m.K_C,
                "channels": m.C,
                "params": m.param_count(),
                "latency_256_ms": round(ms, 2),
            }
        )

    _save_comparison_grid(visual_rows, REPORTS_DIR / "comparison_grid.png")

    payload = {
        "dataset": dataset_label,
        "comparative_benchmark": summary_table,
        "onnx_runtime_benchmark": onnx_results,
        "architecture_ablation": ablation_table,
    }
    (REPORTS_DIR / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"[OK] Saved benchmark report to {REPORTS_DIR / 'benchmark_results.json'}")
    return payload


def _save_comparison_grid(
    rows: list[tuple[str, dict[str, np.ndarray]]], out_path: Path
) -> None:
    if not rows:
        return
    col_names = list(rows[0][1].keys())
    n_rows = len(rows)
    n_cols = len(col_names)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.3 * n_rows), dpi=140)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.patch.set_facecolor("#F5F5F7")

    for r_idx, (title, cols) in enumerate(rows):
        for c_idx, cname in enumerate(col_names):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(cols[cname], 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#D2D2D7")
                spine.set_linewidth(0.8)
            if r_idx == 0:
                ax.set_title(cname, fontsize=8.5, fontweight="bold", color="#1D1D1F", pad=6)
            if c_idx == 0:
                ax.set_ylabel(title, fontsize=8.5, color="#6E6E73")

    plt.tight_layout(pad=0.6)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    results = run_comparative_benchmark()
    print(f"\n=== {results['dataset']} ===")
    for row in results["comparative_benchmark"]:
        print(
            f"{row['method']:<38} | Params: {row['params']:>6,} | "
            f"PSNR: {row['psnr']:5.2f} dB | SSIM: {row['ssim']:.4f} | "
            f"NIQE: {row['niqe']:5.2f} | dE00: {row['delta_e2000']:5.2f} | {row['latency_ms']:6.1f} ms"
        )
    print("\n=== ONNX Runtime Parity & Speedup (512x512) ===")
    for row in results["onnx_runtime_benchmark"]:
        print(
            f"{row['model_name']:<38} | PT: {row['pytorch_ms']:6.1f} ms | "
            f"ONNX: {row['onnx_ms']:6.1f} ms | Speedup: {row['speedup']:.2f}x | "
            f"MaxDiff: {row['max_abs_diff']:.2e}"
        )
