"""Render Apple-styled convergence chart from verified Google Colab Tesla T4 GPU results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = REPO_ROOT / "reports" / "colab_gpu_results.json"
OUT_PNG = REPO_ROOT / "reports" / "colab_ablation_curves.png"


def main() -> None:
    data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    colors = ["#0071E3", "#FF9F0A", "#34C759", "#AF52DE"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#F5F5F7")
        ax.grid(True, color="#D2D2D7", alpha=0.65, linewidth=0.7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#D2D2D7")

    for idx, row in enumerate(data["gpu_trained_ablation"]):
        eps = [c[0] for c in row["curve"]]
        psnrs = [c[1] for c in row["curve"]]
        ssims = [c[2] for c in row["curve"]]
        color = colors[idx % len(colors)]
        ax1.plot(
            eps,
            psnrs,
            marker="o",
            lw=2.2,
            ms=4.5,
            color=color,
            label=f"{row['config']} ({row['best_val_psnr']:.2f} dB)",
        )
        ax2.plot(
            eps,
            ssims,
            marker="o",
            lw=2.2,
            ms=4.5,
            color=color,
            label=f"{row['config']} ({row['best_val_ssim']:.4f})",
        )

    ax1.set_title(
        "LOL-v1 eval15 Validation PSNR (NVIDIA Tesla T4 · FP16 AMP)",
        fontsize=10.5,
        fontweight="bold",
        color="#1D1D1F",
        pad=10,
    )
    ax1.set_xlabel("Epoch", color="#6E6E73")
    ax1.set_ylabel("PSNR (dB)", color="#6E6E73")
    ax1.legend(fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#E5E5EA")

    ax2.set_title(
        "LOL-v1 eval15 Validation SSIM (NVIDIA Tesla T4 · FP16 AMP)",
        fontsize=10.5,
        fontweight="bold",
        color="#1D1D1F",
        pad=10,
    )
    ax2.set_xlabel("Epoch", color="#6E6E73")
    ax2.set_ylabel("SSIM", color="#6E6E73")
    ax2.legend(fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#E5E5EA")

    plt.tight_layout(pad=1.2)
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Rendered Apple-styled chart -> {OUT_PNG}")


if __name__ == "__main__":
    main()
