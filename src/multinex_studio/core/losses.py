"""Training Losses and Learning Rate Schedules for Multinex (CVPR 2026).

Implements the paper's Hybrid Loss:
    L(y_pred, y_true) = w_mse * MSE(y_pred, y_true)
                      + w_msssim * (1 - MS-SSIM(y_pred, y_true))
                      + w_perc * L_VGG(y_pred, y_true)

and the two-cycle Cosine Annealing Restart Cyclic LR schedule.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


def _gaussian_kernel_2d(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.expand(channels, 1, window_size, window_size).contiguous()


def _ssim_components(
    x: torch.Tensor,
    y: torch.Tensor,
    window: torch.Tensor,
    data_range: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    channels = x.shape[1]
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = (F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x_sq).clamp_min(0.0)
    sigma_y_sq = (F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y_sq).clamp_min(0.0)
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    cs = (2.0 * sigma_xy + c2) / (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = ((2.0 * mu_xy + c1) / (mu_x_sq + mu_y_sq + c1)) * cs
    return ssim_map.mean(dim=(1, 2, 3)), cs.clamp_min(1e-6).mean(dim=(1, 2, 3))


class MultiscaleSSIMLoss(nn.Module):
    """Differentiable Multi-Scale SSIM loss ``1 - MS-SSIM`` with adaptive scale count."""

    DEFAULT_WEIGHTS: Sequence[float] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.clamp(0.0, self.data_range)
        target = target.clamp(0.0, self.data_range)
        _, channels, h, w = pred.shape

        # Determine how many downsampling scales fit safely inside (h, w)
        max_scales = 1
        cur_min = min(h, w)
        while max_scales < len(self.DEFAULT_WEIGHTS) and (cur_min // 2) >= self.window_size:
            max_scales += 1
            cur_min //= 2

        weights = torch.tensor(
            self.DEFAULT_WEIGHTS[:max_scales],
            device=pred.device,
            dtype=pred.dtype,
        )
        weights = weights / weights.sum()
        window = _gaussian_kernel_2d(
            min(self.window_size, min(h, w) | 1),
            self.sigma,
            channels,
            pred.device,
            pred.dtype,
        )

        mcs_list: list[torch.Tensor] = []
        x, y = pred, target
        for level in range(max_scales):
            ssim_val, cs_val = _ssim_components(x, y, window, self.data_range)
            if level < max_scales - 1:
                mcs_list.append(cs_val.clamp_min(1e-6))
                x = F.avg_pool2d(x, kernel_size=2, stride=2)
                y = F.avg_pool2d(y, kernel_size=2, stride=2)
            else:
                mcs_list.append(ssim_val.clamp_min(1e-6))

        stacked = torch.stack(mcs_list, dim=0)  # (S, B)
        ms_ssim = torch.prod(stacked ** weights.view(-1, 1), dim=0)
        return 1.0 - ms_ssim.mean()


class VGGPerceptualLoss(nn.Module):
    """Lightweight VGG16 feature-space perceptual L1 loss (lazy-loaded)."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        features = vgg16(weights=VGG16_Weights.DEFAULT).features[:16].eval()
        for p in features.parameters():
            p.requires_grad = False
        self.features = features
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = (pred.clamp(0.0, 1.0) - self.mean) / self.std
        t = (target.clamp(0.0, 1.0) - self.mean) / self.std
        return F.l1_loss(self.features(p), self.features(t))


class HybridLoss(nn.Module):
    """Multinex CVPR 2026 Hybrid Loss: ``w_mse * MSE + w_msssim * MS-SSIM + w_perc * VGG``."""

    def __init__(
        self,
        w_mse: float = 1.0,
        w_msssim: float = 0.2,
        w_perc: float = 0.01,
    ) -> None:
        super().__init__()
        self.w_mse = w_mse
        self.w_msssim = w_msssim
        self.w_perc = w_perc
        self.mse = nn.MSELoss()
        self.ms_ssim = MultiscaleSSIMLoss()
        self._vgg: VGGPerceptualLoss | None = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = pred.new_tensor(0.0)
        if self.w_mse > 0.0:
            total = total + self.w_mse * self.mse(pred, target)
        if self.w_msssim > 0.0:
            total = total + self.w_msssim * self.ms_ssim(pred, target)
        if self.w_perc > 0.0:
            if self._vgg is None:
                self._vgg = VGGPerceptualLoss().to(pred.device)
            total = total + self.w_perc * self._vgg(pred, target)
        return total


class CosineAnnealingRestartCyclicLR(_LRScheduler):
    """Multi-cycle Cosine Annealing LR scheduler matching Multinex training protocol."""

    def __init__(
        self,
        optimizer: Optimizer,
        periods: Sequence[int],
        restart_weights: Sequence[float] = (1.0,),
        eta_mins: Sequence[float] = (1e-6,),
        last_epoch: int = -1,
    ) -> None:
        self.periods = list(periods)
        self.restart_weights = list(restart_weights)
        self.eta_mins = list(eta_mins)
        self.cumulative_periods = [
            sum(self.periods[: i + 1]) for i in range(len(self.periods))
        ]
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        idx = 0
        for i, cum in enumerate(self.cumulative_periods):
            if self.last_epoch <= cum:
                idx = i
                break
        else:
            idx = len(self.periods) - 1

        nearest_restart = 0 if idx == 0 else self.cumulative_periods[idx - 1]
        current_period = self.periods[idx]
        current_weight = self.restart_weights[min(idx, len(self.restart_weights) - 1)]
        eta_min = self.eta_mins[min(idx, len(self.eta_mins) - 1)]

        progress = min(1.0, max(0.0, (self.last_epoch - nearest_restart) / max(1, current_period)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            eta_min + current_weight * (base_lr - eta_min) * cosine
            for base_lr in self.base_lrs
        ]
