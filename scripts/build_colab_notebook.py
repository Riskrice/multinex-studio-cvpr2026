"""Build a 100% self-contained Google Colab GPU notebook for Multinex (CVPR 2026).

Embeds our clean `src/`, `configs/`, `pyproject.toml`, `README.md`, and `NOTICE`
inside a compact gzip/zip base64 cell so uploading a single `.ipynb` to Colab
runs end-to-end with zero external repo dependencies.
"""

from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NOTEBOOK = REPO_ROOT / "notebooks" / "Multinex_CVPR2026_Colab_GPU.ipynb"


def build_embedded_bundle_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in ("pyproject.toml", "README.md", "NOTICE"):
            p = REPO_ROOT / rel
            if p.exists():
                zf.write(p, rel)
        for folder in ("configs", "src"):
            for p in sorted((REPO_ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    zf.write(p, p.relative_to(REPO_ROOT).as_posix())
    raw = buf.getvalue()
    print(f"[OK] Bundled multinex_studio package: {len(raw) / 1024:.1f} KB compressed")
    return base64.b64encode(raw).decode("ascii")


def make_code_cell(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def make_md_cell(lines: list[str]) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines else []),
    }


def main() -> None:
    bundle_b64 = build_embedded_bundle_b64()
    # Wrap base64 cleanly at 100 chars per line
    b64_chunks = [bundle_b64[i : i + 100] for i in range(0, len(bundle_b64), 100)]
    b64_lines = ['BUNDLE_B64 = ('] + [f'    "{chunk}"' for chunk in b64_chunks] + [")"]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "accelerator": "GPU",
        },
        "cells": [
            make_md_cell([
                "# Multinex (CVPR 2026) — GPU Training, Official LOL-v1 Reproduction & Full Ablation Study",
                "",
                "Self-contained Google Colab GPU notebook implementing **Multinex: Lightweight Low-Light Image Enhancement via Multi-prior Retinex** (*Brateanu et al., CVPR 2026, `arXiv:2604.10359`*).",
                "",
                "**Pipeline stages executed on Colab GPU:**",
                "1. Verify CUDA GPU & install runtime dependencies.",
                "2. Unpack & install the embedded `multinex-studio` package (exact standalone core).",
                "3. Download the **complete official LOL-v1 dataset** (`our485` 485 training pairs + `eval15` 15 real test pairs) from HuggingFace (`okita-souji/LOLv1`).",
                "4. Reproduce **Official CVPR 2026 Table 1 on LOL-v1 `eval15`** (single-pass & **8× Self-Ensemble TTA**, PSNR, SSIM, ΔE2000, NIQE, GPU ms).",
                "5. Train a **Full Multi-Prior Ablation Study on GPU** (`Full Multinex 45K`, `No Prior-Guided Attention`, `Single-Prior Baseline`, `Multinex-Nano 0.7K`) on `our485` and evaluate on `eval15`.",
                "6. Plot convergence curves, export trained `.pth` & `.onnx`, and summarize all JSON metrics.",
            ]),
            make_code_cell([
                "#@title 1. Check GPU & Install Dependencies",
                "!nvidia-smi",
                "!pip -q install pyyaml scikit-image opencv-python-headless onnx onnxruntime rich typer",
                "",
                "import base64, io, json, os, shutil, sys, time, urllib.request, zipfile",
                "from pathlib import Path",
                "import numpy as np",
                "import torch",
                "import matplotlib.pyplot as plt",
                "",
                "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'",
                "gpu_name = torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'",
                "print(f'Active Device: {DEVICE} ({gpu_name}) | PyTorch: {torch.__version__}')",
            ]),
            make_code_cell([
                "#@title 2. Unpack & Install Embedded `multinex-studio` Package",
                "WORKDIR = Path('/content/multinex_studio')",
                "if WORKDIR.exists():",
                "    shutil.rmtree(WORKDIR)",
                "WORKDIR.mkdir(parents=True, exist_ok=True)",
                "",
                *b64_lines,
                "",
                "with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64)), 'r') as zf:",
                "    zf.extractall(WORKDIR)",
                "",
                "os.chdir(WORKDIR)",
                "sys.path.insert(0, str(WORKDIR / 'src'))",
                "import multinex_studio",
                "print(f'[OK] Unpacked & imported multinex_studio v{multinex_studio.__version__} at {WORKDIR}')",
            ]),
            make_code_cell([
                "#@title 3. Download Complete Official LOL-v1 Dataset (our485 + eval15)",
                "DATA_ROOT = WORKDIR / 'data' / 'LOL-v1'",
                "DATA_ROOT.mkdir(parents=True, exist_ok=True)",
                "",
                "def download_and_extract(url: str, target_dir: Path):",
                "    if (target_dir / 'low').exists() and len(list((target_dir / 'low').glob('*.png'))) > 0:",
                "        print(f'[CACHED] {target_dir}: {len(list((target_dir / \"low\").glob(\"*.png\")))} pairs')",
                "        return",
                "    zpath = DATA_ROOT / f'{target_dir.name}.zip'",
                "    print(f'Downloading {url} ...')",
                "    req = urllib.request.Request(url, headers={'User-Agent': 'MultinexStudio/1.0'})",
                "    with urllib.request.urlopen(req, timeout=120) as resp:",
                "        zpath.write_bytes(resp.read())",
                "    tmp = DATA_ROOT / f'_tmp_{target_dir.name}'",
                "    shutil.rmtree(tmp, ignore_errors=True)",
                "    with zipfile.ZipFile(zpath, 'r') as zf:",
                "        zf.extractall(tmp)",
                "    low_src = next(p for p in tmp.rglob('*') if p.is_dir() and p.name.lower() in ('low', 'input') and any(p.glob('*.png')))",
                "    high_src = next(p for p in tmp.rglob('*') if p.is_dir() and p.name.lower() in ('high', 'target', 'gt') and any(p.glob('*.png')))",
                "    (target_dir / 'low').mkdir(parents=True, exist_ok=True)",
                "    (target_dir / 'high').mkdir(parents=True, exist_ok=True)",
                "    for f in sorted(low_src.glob('*.png')): shutil.copy2(f, target_dir / 'low' / f.name)",
                "    for f in sorted(high_src.glob('*.png')): shutil.copy2(f, target_dir / 'high' / f.name)",
                "    shutil.rmtree(tmp, ignore_errors=True)",
                "    zpath.unlink(missing_ok=True)",
                "    print(f'[OK] {target_dir}: {len(list((target_dir / \"low\").glob(\"*.png\")))} pairs')",
                "",
                "download_and_extract('https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/train.zip', DATA_ROOT / 'our485')",
                "download_and_extract('https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/test.zip', DATA_ROOT / 'eval15')",
            ]),
            make_code_cell([
                "#@title 4. Reproduce Official CVPR 2026 Table 1 on LOL-v1 eval15 (GPU + 8x TTA)",
                "from multinex_studio.pipeline.engine import MultinexEngine, load_rgb_image",
                "",
                "eval_low = sorted((DATA_ROOT / 'eval15' / 'low').glob('*.png'))",
                "eval_high_dir = DATA_ROOT / 'eval15' / 'high'",
                "",
                "table1_rows = []",
                "for ckpt_key in ('multinex_lolv1', 'nano_lolv1'):",
                "    eng = MultinexEngine(ckpt_key, device=DEVICE, auto_download=True)",
                "    # Warmup GPU",
                "    _ = eng.enhance(load_rgb_image(eval_low[0]), backend='pytorch', use_tiling=False)",
                "    if DEVICE == 'cuda': torch.cuda.synchronize()",
                "    for use_tta in (False, True):",
                "        psnrs, ssims, des, niqes, lats = [], [], [], [], []",
                "        for lp in eval_low:",
                "            low = load_rgb_image(lp)",
                "            gt = load_rgb_image(eval_high_dir / lp.name)",
                "            if DEVICE == 'cuda': torch.cuda.synchronize()",
                "            res = eng.enhance(low, backend='pytorch', use_tiling=False, self_ensemble=use_tta, reference_rgb=gt)",
                "            if DEVICE == 'cuda': torch.cuda.synchronize()",
                "            psnrs.append(res.metrics.psnr)",
                "            ssims.append(res.metrics.ssim)",
                "            des.append(res.metrics.delta_e2000)",
                "            if res.metrics.niqe is not None: niqes.append(res.metrics.niqe)",
                "            lats.append(res.latency_ms)",
                "        row = {",
                "            'model': eng.spec.display_name + (' + 8x TTA' if use_tta else ''),",
                "            'params': eng.params_count,",
                "            'psnr': round(float(np.mean(psnrs)), 2),",
                "            'ssim': round(float(np.mean(ssims)), 4),",
                "            'delta_e2000': round(float(np.mean(des)), 2),",
                "            'niqe': round(float(np.mean(niqes)), 2) if niqes else None,",
                "            'latency_ms': round(float(np.mean(lats)), 2),",
                "        }",
                "        table1_rows.append(row)",
                "        print(f\"{row['model']:<42} | Params: {row['params']:>6,} | PSNR: {row['psnr']:5.2f} dB | SSIM: {row['ssim']:.4f} | dE00: {row['delta_e2000']:5.2f} | GPU: {row['latency_ms']:6.2f} ms\")",
            ]),
            make_code_cell([
                "#@title 5. Full GPU Multi-Prior Ablation Training Study on LOL-v1 (our485 -> eval15)",
                "from multinex_studio.core.multinex import Multinex, MultinexNano",
                "from multinex_studio.pipeline.train import train_multinex",
                "",
                "EPOCHS = 25 if DEVICE == 'cuda' else 4  #@param {type:'integer'}",
                "PATCH_SIZE = 256  #@param {type:'integer'}",
                "BATCH_SIZE = 8 if DEVICE == 'cuda' else 4  #@param {type:'integer'}",
                "",
                "optimal_illum = dict(mean=False, rec709=True, vmax=True, lightness=True, ycgco=False, l2norm=True)",
                "optimal_chroma = dict(yuv_uv=False, ycbcr_cbcr=True, opponent=False, chroma_rg=True, hsv_s=True)",
                "",
                "ablations = {",
                "    'Full Multinex (45K · Optimal Priors + Attn)': Multinex(",
                "        base_channels=40, width_mult=2.0, target_params=45000, illum_mid=3, chroma_mid=3,",
                "        reduction_ratio=8, per_illum_proj=False, per_chroma_proj=False, use_illum_attn=True,",
                "        use_chroma_attn=True, luma_head_act=None, chroma_head_act=None,",
                "        illum_flags=optimal_illum, chroma_flags=optimal_chroma",
                "    ),",
                "    'No Prior-Guided Attention': Multinex(",
                "        base_channels=24, width_mult=1.0, illum_mid=3, chroma_mid=3,",
                "        reduction_ratio=8, per_illum_proj=False, per_chroma_proj=False, use_illum_attn=False,",
                "        use_chroma_attn=False, luma_head_act=None, chroma_head_act=None,",
                "        illum_flags=optimal_illum, chroma_flags=optimal_chroma",
                "    ),",
                "    'Single-Prior Baseline (Rec.709 + S only)': Multinex(",
                "        base_channels=24, width_mult=1.0, illum_mid=3, chroma_mid=3,",
                "        reduction_ratio=8, per_illum_proj=False, per_chroma_proj=False, use_illum_attn=True,",
                "        use_chroma_attn=True, luma_head_act=None, chroma_head_act=None,",
                "        illum_flags=dict(mean=False, rec709=True, vmax=False, lightness=False, ycgco=False, l2norm=False),",
                "        chroma_flags=dict(yuv_uv=False, ycbcr_cbcr=False, opponent=False, chroma_rg=False, hsv_s=True)",
                "    ),",
                "    'Multinex-Nano (0.7K Ultra-Micro)': MultinexNano(",
                "        base_channels=3, width_mult=1.0, illum_mid=1, chroma_mid=1,",
                "        reduction_ratio=3, per_illum_proj=False, per_chroma_proj=False, use_illum_attn=True,",
                "        use_chroma_attn=True, luma_head_act=None, chroma_head_act=None,",
                "        illum_flags=optimal_illum, chroma_flags=optimal_chroma",
                "    ),",
                "}",
                "",
                "ablation_results = {}",
                "for name, model in ablations.items():",
                "    slug = ''.join(ch if ch.isalnum() else '_' for ch in name.lower()).strip('_')",
                "    t0 = time.perf_counter()",
                "    print(f'\\n=== Training {name} ({model.param_count():,} params, {EPOCHS} epochs on {DEVICE}) ===')",
                "    summary = train_multinex(",
                "        model=model,",
                "        train_low=DATA_ROOT / 'our485' / 'low',",
                "        train_high=DATA_ROOT / 'our485' / 'high',",
                "        val_low=DATA_ROOT / 'eval15' / 'low',",
                "        val_high=DATA_ROOT / 'eval15' / 'high',",
                "        output_dir=WORKDIR / 'runs' / 'colab_ablation' / slug,",
                "        epochs=EPOCHS,",
                "        patch_size=PATCH_SIZE,",
                "        batch_size=BATCH_SIZE,",
                "        lr=4e-4,",
                "        w_mse=1.0,",
                "        w_msssim=0.2,",
                "        w_perc=0.0,",
                "        device=DEVICE,",
                "    )",
                "    summary['train_seconds'] = round(time.perf_counter() - t0, 1)",
                "    ablation_results[name] = summary",
                "    print(f\"  [DONE in {summary['train_seconds']}s] Best Val PSNR: {summary['best_val_psnr']:.2f} dB | Final SSIM: {summary['final_val_ssim']:.4f}\")",
            ]),
            make_code_cell([
                "#@title 6. Plot Training Convergence Curves, Export Trained ONNX & Summary JSON",
                "from multinex_studio.pipeline.onnx_runtime import export_to_onnx",
                "",
                "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), dpi=130)",
                "for name, summary in ablation_results.items():",
                "    ep = [h['epoch'] for h in summary['history']]",
                "    ax1.plot(ep, [h['val_psnr'] for h in summary['history']], marker='o', markersize=3, label=f\"{name} ({summary['best_val_psnr']:.2f} dB)\")",
                "    ax2.plot(ep, [h['val_ssim'] for h in summary['history']], marker='o', markersize=3, label=name)",
                "ax1.set_title('LOL-v1 eval15 Validation PSNR (dB)'); ax1.set_xlabel('Epoch'); ax1.set_ylabel('PSNR (dB)'); ax1.grid(alpha=0.25); ax1.legend(fontsize=8)",
                "ax2.set_title('LOL-v1 eval15 Validation SSIM'); ax2.set_xlabel('Epoch'); ax2.set_ylabel('SSIM'); ax2.grid(alpha=0.25); ax2.legend(fontsize=8)",
                "plt.tight_layout(); plt.show()",
                "",
                "full_name = 'Full Multinex (45K · Optimal Priors + Attn)'",
                "full_slug = ''.join(ch if ch.isalnum() else '_' for ch in full_name.lower()).strip('_')",
                "best_model = ablations[full_name]",
                "ckpt = torch.load(WORKDIR / 'runs' / 'colab_ablation' / full_slug / 'best.pth', map_location='cpu', weights_only=False)",
                "best_model.load_state_dict(ckpt['params'])",
                "onnx_out = export_to_onnx(best_model, WORKDIR / 'runs' / 'colab_ablation' / 'multinex_45k_trained.onnx')",
                "",
                "final_report = {",
                "    'device': f'{DEVICE} ({gpu_name})',",
                "    'epochs': EPOCHS,",
                "    'table1_official_eval15': table1_rows,",
                "    'trained_ablation_summary': {",
                "        k: {",
                "            'params': v['params'],",
                "            'best_val_psnr': v['best_val_psnr'],",
                "            'final_val_ssim': v['final_val_ssim'],",
                "            'train_seconds': v['train_seconds'],",
                "        }",
                "        for k, v in ablation_results.items()",
                "    },",
                "    'trained_onnx_kb': round(onnx_out.stat().st_size / 1024.0, 2),",
                "}",
                "report_path = WORKDIR / 'runs' / 'colab_ablation' / 'colab_gpu_report.json'",
                "report_path.write_text(json.dumps(final_report, indent=2), encoding='utf-8')",
                "print('\\n=== COLAB GPU FINAL REPORT ===')",
                "print(json.dumps(final_report, indent=2))",
            ]),
        ],
    }

    OUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    OUT_NOTEBOOK.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote self-contained Colab notebook -> {OUT_NOTEBOOK} ({OUT_NOTEBOOK.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
