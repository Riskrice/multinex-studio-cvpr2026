"""Reproducible Paired Training & Fine-Tuning Pipeline for Multinex (CVPR 2026).

Implements the exact training methodology of Brateanu et al. (CVPR 2026):
  - Paired random crop + geometric augmentations (flips & 90-deg rotations)
  - Beta-distributed MixUp augmentation
  - HybridLoss (MSE + MS-SSIM + optional VGG perceptual loss)
  - Adam optimizer with gradient norm clipping & Cosine Annealing Restart Cyclic LR
  - Automated PSNR/SSIM validation and best-checkpoint persistence
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from multinex_studio.core.losses import CosineAnnealingRestartCyclicLR, HybridLoss
from multinex_studio.core.multinex import _BaseMultinex, build_model_from_config
from multinex_studio.metrics.quality import compute_psnr, compute_ssim

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def set_deterministic_seed(seed: int = 100) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PairedLowLightDataset(Dataset):
    """Paired (low-light, normal-light) image dataset with optional RAM preloading."""

    def __init__(
        self,
        low_dir: Path | str,
        high_dir: Path | str,
        patch_size: int | None = 128,
        augment: bool = True,
        cache_in_ram: bool = False,
    ) -> None:
        self.low_dir = Path(low_dir)
        self.high_dir = Path(high_dir)
        self.patch_size = patch_size
        self.augment = augment
        self.cache_in_ram = cache_in_ram

        low_files = sorted(
            p for p in self.low_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
        )
        self.pairs: list[tuple[Path, Path]] = []
        for lp in low_files:
            hp = self.high_dir / lp.name
            if hp.exists():
                self.pairs.append((lp, hp))
        if not self.pairs:
            raise ValueError(
                f"No matching image pairs found in {self.low_dir} and {self.high_dir}"
            )
        self._ram_cache: list[tuple[np.ndarray, np.ndarray]] | None = (
            [(self._load(lp), self._load(hp)) for lp, hp in self.pairs]
            if cache_in_ram
            else None
        )

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _load(path: Path) -> np.ndarray:
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._ram_cache is not None:
            low, high = self._ram_cache[idx]
        else:
            lp, hp = self.pairs[idx]
            low = self._load(lp)
            high = self._load(hp)

        h, w, _ = low.shape
        if self.patch_size is not None and h >= self.patch_size and w >= self.patch_size:
            y0 = random.randint(0, h - self.patch_size)
            x0 = random.randint(0, w - self.patch_size)
            low = low[y0 : y0 + self.patch_size, x0 : x0 + self.patch_size]
            high = high[y0 : y0 + self.patch_size, x0 : x0 + self.patch_size]

        if self.augment:
            if random.random() < 0.5:
                low = np.ascontiguousarray(low[:, ::-1, :])
                high = np.ascontiguousarray(high[:, ::-1, :])
            if random.random() < 0.5:
                low = np.ascontiguousarray(low[::-1, :, :])
                high = np.ascontiguousarray(high[::-1, :, :])
            k = random.randint(0, 3)
            if k:
                low = np.ascontiguousarray(np.rot90(low, k))
                high = np.ascontiguousarray(np.rot90(high, k))

        low_t = torch.from_numpy(np.transpose(low, (2, 0, 1)))
        high_t = torch.from_numpy(np.transpose(high, (2, 0, 1)))
        return low_t, high_t


def apply_mixup(
    low: torch.Tensor,
    high: torch.Tensor,
    prob: float = 0.3,
    beta: float = 1.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    if low.shape[0] < 2 or random.random() > prob:
        return low, high
    lam = float(np.random.beta(beta, beta))
    perm = torch.randperm(low.shape[0], device=low.device)
    return lam * low + (1.0 - lam) * low[perm], lam * high + (1.0 - lam) * high[perm]


def train_multinex(
    model: _BaseMultinex,
    train_low: Path | str,
    train_high: Path | str,
    val_low: Path | str,
    val_high: Path | str,
    output_dir: Path | str,
    epochs: int = 15,
    patch_size: int = 128,
    batch_size: int = 4,
    lr: float = 4e-4,
    min_lr: float = 1e-6,
    w_mse: float = 1.0,
    w_msssim: float = 0.2,
    w_perc: float = 0.0,
    mixup_prob: float = 0.3,
    mixup_beta: float = 1.2,
    grad_clip: float = 1.0,
    seed: int = 100,
    device: str = "cpu",
    use_amp: bool = True,
    cache_in_ram: bool = True,
) -> dict:
    """Train or fine-tune a Multinex model with optional CUDA FP16 AMP & RAM caching."""
    set_deterministic_seed(seed)
    dev = torch.device(device)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = PairedLowLightDataset(
        train_low, train_high, patch_size=patch_size, augment=True, cache_in_ram=cache_in_ram
    )
    val_ds = PairedLowLightDataset(
        val_low, val_high, patch_size=None, augment=False, cache_in_ram=cache_in_ram
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=(dev.type == "cuda")
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = model.to(dev)
    criterion = HybridLoss(w_mse=w_mse, w_msssim=w_msssim, w_perc=w_perc).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    total_steps = max(1, epochs * len(train_loader))
    p1 = max(1, total_steps // 3)
    p2 = max(1, total_steps - p1)
    scheduler = CosineAnnealingRestartCyclicLR(
        optimizer, periods=[p1, p2], restart_weights=[1.0, 1.0], eta_mins=[lr * 0.5, min_lr]
    )

    best_psnr = -1.0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for low, high in train_loader:
            low, high = low.to(dev, non_blocking=True), high.to(dev, non_blocking=True)
            low, high = apply_mixup(low, high, prob=mixup_prob, beta=mixup_beta)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                pred = model(low)
                loss = criterion(pred, high)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))

        # Validation
        model.eval()
        psnrs: list[float] = []
        ssims: list[float] = []
        with torch.no_grad():
            for low, high in val_loader:
                pred = model(low.to(dev)).clamp(0.0, 1.0)[0].cpu().numpy()
                gt = high[0].numpy()
                pred_hwc = np.transpose(pred, (1, 2, 0))
                gt_hwc = np.transpose(gt, (1, 2, 0))
                psnrs.append(compute_psnr(pred_hwc, gt_hwc))
                ssims.append(compute_ssim(pred_hwc, gt_hwc))

        val_psnr = float(np.mean(psnrs))
        val_ssim = float(np.mean(ssims))
        record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 6),
            "val_psnr": round(val_psnr, 4),
            "val_ssim": round(val_ssim, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
        }
        history.append(record)

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({"params": model.state_dict(), "epoch": epoch, "val_psnr": val_psnr}, out / "best.pth")

    torch.save({"params": model.state_dict(), "epoch": epochs}, out / "last.pth")
    summary = {
        "best_val_psnr": round(best_psnr, 4),
        "final_val_psnr": history[-1]["val_psnr"],
        "final_val_ssim": history[-1]["val_ssim"],
        "params": model.param_count(),
        "history": history,
    }
    (out / "training_history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_from_yaml(config_path: Path | str) -> dict:
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    model = build_model_from_config(cfg["model_config"])
    data = cfg["data"]
    tr = cfg["training"]
    loss_cfg = tr["loss"]
    return train_multinex(
        model=model,
        train_low=data["train_low"],
        train_high=data["train_high"],
        val_low=data["val_low"],
        val_high=data["val_high"],
        output_dir=tr["output_dir"],
        epochs=tr["epochs"],
        patch_size=data["patch_size"],
        batch_size=data["batch_size"],
        lr=tr["lr"],
        min_lr=tr["min_lr"],
        w_mse=loss_cfg["w_mse"],
        w_msssim=loss_cfg["w_msssim"],
        w_perc=loss_cfg["w_perc"],
        mixup_prob=data.get("mixup_prob", 0.3),
        mixup_beta=data.get("mixup_beta", 1.2),
        grad_clip=tr.get("grad_clip", 1.0),
        seed=cfg.get("seed", 100),
    )
