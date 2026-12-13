# Multinex Studio · CVPR 2026 Implementation & Engineering Suite

[![CVPR 2026](https://img.shields.io/badge/CVPR-2026-0071E3?style=flat-square)](https://arxiv.org/abs/2604.10359)
[![arXiv](https://img.shields.io/badge/arXiv-2604.10359-B31B1B?style=flat-square)](https://arxiv.org/abs/2604.10359)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Riskrice/multinex-studio-cvpr2026/blob/main/notebooks/Multinex_CVPR2026_Colab_GPU.ipynb)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20Included-1D1D1F?style=flat-square)](docs/Multinex_CVPR2026_arXiv_2604.10359.pdf)
[![CI](https://github.com/Riskrice/multinex-studio-cvpr2026/actions/workflows/ci.yml/badge.svg)](https://github.com/Riskrice/multinex-studio-cvpr2026/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square)](pyproject.toml)

An engineering-grade, standalone implementation of **Multinex: Lightweight Low-Light Image Enhancement via Multi-prior Retinex** (*Alexandru Brateanu, Tingting Mu, Codruta O. Ancuti, and Cosmin Ancuti*, **IEEE/CVF CVPR 2026**, [arXiv:2604.10359](https://arxiv.org/abs/2604.10359) · [Local PDF](docs/Multinex_CVPR2026_arXiv_2604.10359.pdf)).

Built with zero framework bloat (`BasicSR`-free), **1:1 Table 1 reproduction (`23.18 dB` / `19.42 dB`)** with official CVPR 2026 checkpoints (`strict=True`), **ONNX Runtime** CPU acceleration (`1.50×`), **8× Self-Ensemble (TTA)**, **4K Hann-window tiled inference**, **FP16 AMP GPU training**, a turnkey **Google Colab GPU Notebook**, automated verification (`18/18 pytest`), and an **Apple HIG bilingual Web Studio (English LTR + Egyptian Arabic RTL)** with 60 FPS Retinex blending and smart `ⓘ` guidance popovers.

---

## 1. Scientific Formulation & Equation-to-Code Mapping

Rather than reconstructing an entire illuminated image from scratch inside a single color space (RGB or HSV), **Multinex** decouples low-light enhancement into **analytic Multi-Prior Stacks** feeding a dual-branch **Retinex Residual** network:

### 1.1 Analytic Illumination Prior Stack ($K_L$ channels)
Given $I_{\text{in}} = (R, G, B) \in [0, 1]^{3 \times H \times W}$, the zero-parameter `IlluminationExtractor` computes up to 6 closed-form illumination priors (optimal CVPR 2026 config uses 4):

| Prior | Equation | Implemented In |
| :--- | :--- | :--- |
| **Rec.709 Luma** | $L_{\text{rec709}} = 0.2126R + 0.7152G + 0.0722B$ | `src/multinex_studio/core/priors.py` |
| **Max-RGB (HSV V)** | $L_{\text{vmax}} = \max(R, G, B)$ | `src/multinex_studio/core/priors.py` |
| **HSL Lightness** | $L_{\text{light}} = \frac{1}{2}(\max(R,G,B) + \min(R,G,B))$ | `src/multinex_studio/core/priors.py` |
| **Spectral $\ell_2$ Norm** | $L_{\ell_2} = \sqrt{R^2 + G^2 + B^2 + \epsilon}$ | `src/multinex_studio/core/priors.py` |
| Channel Mean *(optional)* | $(R+G+B)/3$ | `src/multinex_studio/core/priors.py` |
| YCgCo Luma *(optional)* | $0.25R + 0.50G + 0.25B$ | `src/multinex_studio/core/priors.py` |

### 1.2 Analytic Chrominance Prior Stack ($K_C$ channels)
The zero-parameter `ChrominanceExtractor` extracts illumination-resilient chromaticity representations (optimal CVPR 2026 config uses 5 channels):

| Prior Family | Equation | Implemented In |
| :--- | :--- | :--- |
| **BT.601 $C_b, C_r$** | $C_b = -0.1687R - 0.3313G + 0.5B$, $C_r = 0.5R - 0.4187G - 0.0813B$ | `src/multinex_studio/core/priors.py` |
| **Normalized Chromaticity $(r, g)$** | $r = \frac{R}{\max(R+G+B,\epsilon)}$, $g = \frac{G}{\max(R+G+B,\epsilon)}$ | `src/multinex_studio/core/priors.py` |
| **HSV Saturation $S$** | $S = \frac{\max(R,G,B) - \min(R,G,B)}{\max(\max(R,G,B),\epsilon)}$ | `src/multinex_studio/core/priors.py` |
| BT.601 YUV / Opponent *(optional)* | $U, V$ and $O_1 = \frac{R-G}{\sqrt{2}}, O_2 = \frac{R+G-2B}{\sqrt{6}}$ | `src/multinex_studio/core/priors.py` |

### 1.3 Dual-Branch MSEF Fusion & Retinex Residual
Each branch applies $1\times 1$ stem projection, **Multi-Scale Efficient Feature (`MSEFBlock`)** blocks combining $3\times 3$ depthwise convolution with Squeeze-Excitation (`tanh` gating) via multiplicative residual fusion:
$$\text{MSEF}(x) = \text{DWConv}_{3\times 3}(\tilde{x}) \odot \text{SE}(\tilde{x}) + x$$
modulated by **Prior-Guided Spatial Attention** ($7\times 7$ depthwise convolution directly on the raw prior stack):
$$f \leftarrow f \odot \sigma\!\left(\text{Proj}_{1\times 1}(\text{DWConv}_{7\times 7}(\text{Stack}))\right)$$
Finally, the illumination head $\hat{L} \in \mathbb{R}^{1\times H\times W}$ and chrominance head $\hat{C} \in \mathbb{R}^{3\times H\times W}$ fuse via the **Retinex Residual**:
$$\hat{I} = I_{\text{in}} + \hat{C} \odot \hat{L}$$

### 1.4 Hybrid Training Objective
$$\mathcal{L}(\hat{I}, I_{\text{gt}}) = w_{\text{mse}}\mathcal{L}_{\text{MSE}} + w_{\text{ms-ssim}}\left(1 - \text{MS-SSIM}(\hat{I}, I_{\text{gt}})\right) + w_{\text{perc}}\mathcal{L}_{\text{VGG}}$$
implemented in `src/multinex_studio/core/losses.py` alongside `CosineAnnealingRestartCyclicLR` and Beta MixUp augmentation (`src/multinex_studio/pipeline/train.py`).

---

## 2. Measured Official LOL-v1 `eval15` Benchmarks (15 Real Camera Pairs)

All benchmarks below were measured locally via `uv run python scripts/run_benchmarks.py` across **all 15 official real-camera paired test photographs in LOL-v1 `eval15`** (`data/LOL-v1/eval15/`):

### 2.1 Comparative Quality Evaluation (Multinex vs Classical Baselines)

| Method | Parameters | PSNR ↑ (dB) | SSIM ↑ | NIQE ↓ | ΔE2000 ↓ | CPU Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Multinex (45K) · LOL-v1** | **44,620** | **23.18** | **0.8408** | 16.73 | **7.99** | 1298.8 ms |
| **Multinex-Nano (0.7K) · LOL-v1** | **696** | **19.42** | **0.7392** | **16.21** | **11.93** | 134.1 ms |
| Adaptive Gamma | 0 | 16.34 | 0.6425 | 16.41 | 16.02 | 14.6 ms |
| LIME (Guided Illumination) | 0 | 15.30 | 0.5180 | 18.53 | 18.27 | 26.6 ms |
| Multinex-Nano† (0.7K) · Universal No-Ref | 696 | 15.18 | 0.6454 | 17.24 | 18.07 | 134.4 ms |
| Multinex† (45K) · Universal No-Ref | 44,620 | 14.27 | 0.6140 | 16.87 | 20.36 | 1299.0 ms |
| MSRCR (Multi-Scale Retinex) | 0 | 13.35 | 0.4762 | 17.46 | 22.03 | 600.9 ms |
| CLAHE (CIE LAB) | 0 | 9.58 | 0.3947 | 17.22 | 31.93 | 13.7 ms |

![Official LOL-v1 eval15 Visual Comparison Grid](reports/comparison_grid.png)

### 2.2 ONNX Runtime Acceleration & Numerical Parity (512×512 CPU)

| Model | PyTorch CPU | ONNX Runtime CPU | Speedup | Max Abs Diff | ONNX Size |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Multinex (45K) · LOL-v1** | 2574.3 ms | **1710.2 ms** | **1.50×** | `9.54e-07` | **398.3 KB** |
| **Multinex-Nano (0.7K) · LOL-v1** | 57.5 ms | **39.6 ms (25 FPS)** | **1.45×** | `7.15e-07` | **28.7 KB** |

### 2.3 Multi-Prior & Attention Architecture Ablation (256×256 CPU)

| Configuration | $K_L$ / $K_C$ | Channels ($C$) | Parameters | Latency (256×256) |
| :--- | :---: | :---: | ---: | ---: |
| Full Multinex (45K · Optimal Priors + Attn) | 4 / 5 | 39 | 44,620 | 849.6 ms |
| No Prior-Guided Attention | 4 / 5 | 24 | 22,174 | 443.2 ms |
| Single-Prior Baseline (Rec.709 + S only) | 1 / 1 | 24 | 21,488 | 350.3 ms |
| All 15 Analytic Priors (6 Illum + 9 Chroma) | 6 / 9 | 24 | 22,762 | 302.3 ms |
| Multinex-Nano (0.7K Ultra-Micro) | 4 / 5 | 3 | 696 | 21.3 ms |

### 2.4 Verified Google Colab NVIDIA Tesla T4 GPU Results (Official LOL-v1 `our485 → eval15`)

Executed directly on Google Colab Pro (`Tesla T4`, `PyTorch 2.14.1+cu130`, `FP16 AMP`):

| Official LOL-v1 `eval15` Model (Tesla T4 GPU) | Parameters | PSNR ↑ (dB) | SSIM ↑ | ΔE2000 ↓ | GPU Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Multinex (45K) · LOL-v1 + 8× TTA** | **44,620** | **23.21** | **0.8439** | **7.95** | 2613.3 ms |
| **Multinex (45K) · LOL-v1** | 44,620 | 23.18 | 0.8409 | 7.99 | 314.9 ms |
| **Multinex-Nano (0.7K) · LOL-v1 + 8× TTA** | 696 | 19.43 | 0.7412 | 11.93 | 83.5 ms |
| **Multinex-Nano (0.7K) · LOL-v1** | **696** | 19.42 | 0.7392 | 11.93 | **6.10 ms (164 FPS)** |

#### Trained Multi-Prior Ablation Study on LOL-v1 `our485 → eval15` (30 Epochs · FP16 AMP · Tesla T4)

| Configuration | Params | Epoch 1 PSNR | Best PSNR ↑ | Best SSIM ↑ | Train Time (T4) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full Multinex (45K · Multi-Prior + Attn)** | 44,620 | **13.99 dB** | **19.41 dB** | **0.7695** | 635.5 s |
| **No Prior-Guided Attention (Multi-Prior)** | 44,620 | 11.19 dB | **19.46 dB** | **0.7701** | 620.7 s |
| Single-Prior Baseline (`Rec.709 + S` only) | 43,724 | 12.81 dB | 18.86 dB | 0.7554 | 631.0 s |
| Multinex-Nano (0.7K Ultra-Micro) | 696 | 7.41 dB | 13.33 dB | 0.5654 | **23.7 s** |

> **Empirical Takeaways:** Multi-Prior Stacks outperform the Single-Prior Baseline by **+0.55 to +0.60 dB PSNR** and **+0.014 SSIM** under identical 30-epoch training, while Prior-Guided Attention accelerates early convergence by **+2.80 dB at Epoch 1** (`13.99 dB` vs `11.19 dB`).

![Google Colab Tesla T4 GPU Trained Ablation Convergence Curves](reports/colab_ablation_curves.png)

---

## 3. Project Architecture

```text
d:\image processing\
├── configs/                        # Exact CVPR 2026 YAML configs (45K, Nano 0.7K, Training)
├── src/multinex_studio/
│   ├── core/                       # Priors, MSEF/SE blocks, Multinex & Nano archs, HybridLoss, Strict Loader
│   ├── baselines/                  # Classical CLAHE, MSRCR, LIME (Guided Filter), Adaptive Gamma
│   ├── metrics/                    # PSNR, SSIM, CIEDE2000, LOE, Entropy, Colorfulness, RGB Histogram
│   ├── pipeline/                   # InferenceEngine (4K Hann-window tiling), ONNX Runtime, Paired Trainer
│   ├── api/                        # FastAPI server exposing enhancement, prior trace, baselines, benchmarks
│   └── cli.py                      # Typer + Rich CLI (`multinex`)
├── web/                            # Apple HIG Web Studio (Light/Darkroom, Clip-Path Slider, Live Histogram)
├── scripts/                        # Weight downloader, sample generator, benchmark & ablation runner
├── tests/                          # 14 automated mathematical, ONNX parity, tiling & API tests (pytest)
├── weights/                        # Official CVPR 2026 .pth checkpoints + exported .onnx graphs
└── reports/                        # Generated benchmark JSON & visual comparison grids
```

---

## 4. Quickstart

```powershell
# 1. Install environment with uv (Python 3.11 + PyTorch CPU + ONNX Runtime + FastAPI)
uv sync --python 3.11 --extra dev

# 2. Download official CVPR 2026 checkpoints (19 KB – 279 KB each)
uv run multinex download-weights

# 3. Launch the Apple HIG Interactive Web Studio
uv run multinex serve --host 127.0.0.1 --port 8000

# 4. Enhance a single image, folder batch, or low-light video via CLI
uv run multinex enhance input.jpg -o enhanced.png -m multinex_lolv1 -b onnx --tta
uv run multinex enhance-dir data/LOL-v1/eval15/low reports/batch_out -m nano_lolv1 -b onnx
uv run multinex enhance-video dark_clip.mp4 -o bright_clip.mp4 -m nano_lolv1 -b onnx

# 5. Export to ONNX & verify numerical parity
uv run multinex export-onnx -m nano_lolv1

# 6. Train / fine-tune on CPU locally OR open notebooks/Multinex_CVPR2026_Colab_GPU.ipynb on Google Colab T4/A100
uv run multinex train configs/train_default.yaml

# 7. Run automated mathematical, security, ONNX & API test suite (18 tests)
uv run pytest
```

---

## 5. Attribution & Licensing Notice

This repository implements **Multinex (CVPR 2026)** by Alexandru Brateanu, Tingting Mu, Codruta O. Ancuti, and Cosmin Ancuti ([arXiv:2604.10359](https://arxiv.org/abs/2604.10359)). The original Multinex architecture and pretrained checkpoints are © 2026 Alexandru Brateanu under **PolyForm Noncommercial 1.0.0** for non-commercial research and educational use. See [NOTICE](NOTICE).
