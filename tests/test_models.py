"""Architectural, parameter budget, gradient, and checkpoint tests for Multinex."""

from __future__ import annotations

import torch

from multinex_studio.core.checkpoints import CONFIGS_DIR, load_pretrained
from multinex_studio.core.losses import HybridLoss
from multinex_studio.core.multinex import Multinex, MultinexNano, build_model_from_config


def test_multinex_45k_config_and_budget() -> None:
    model = build_model_from_config(CONFIGS_DIR / "multinex_45k.yaml")
    assert isinstance(model, Multinex)
    params = model.param_count()
    assert 30_000 <= params <= 46_000, f"Unexpected Multinex param count: {params}"


def test_multinex_nano_config_and_budget() -> None:
    model = build_model_from_config(CONFIGS_DIR / "multinex_nano_0.7k.yaml")
    assert isinstance(model, MultinexNano)
    params = model.param_count()
    assert 500 <= params <= 1_000, f"Unexpected Multinex-Nano param count: {params}"


def test_odd_dimensions_and_forward_trace() -> None:
    model = build_model_from_config(CONFIGS_DIR / "multinex_nano_0.7k.yaml").eval()
    x = torch.rand(1, 3, 53, 71)
    with torch.no_grad():
        y = model(x)
        trace = model.forward_with_trace(x)

    assert y.shape == x.shape
    assert torch.allclose(y, trace.output, atol=1e-6)
    assert set(trace.illum_priors.keys()) == {"rec709", "vmax", "lightness", "l2norm"}
    assert set(trace.chroma_priors.keys()) == {"Cb", "Cr", "r", "g", "S"}
    assert trace.luma_hat.shape == (1, 1, 53, 71)
    assert trace.chroma_hat.shape == (1, 3, 53, 71)
    assert torch.allclose(trace.retinex_delta, trace.chroma_hat * trace.luma_hat, atol=1e-6)


def test_hybrid_loss_gradient_flow() -> None:
    model = build_model_from_config(CONFIGS_DIR / "multinex_nano_0.7k.yaml").train()
    criterion = HybridLoss(w_mse=1.0, w_msssim=0.2, w_perc=0.0)
    x = torch.rand(2, 3, 64, 64)
    gt = torch.rand(2, 3, 64, 64)

    pred = model(x)
    loss = criterion(pred, gt)
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_official_checkpoints_strict_load() -> None:
    for key in ("multinex_noref", "nano_noref"):
        model, spec = load_pretrained(key, device="cpu", auto_download=True, strict=True)
        x = torch.full((1, 3, 32, 32), 0.1)
        with torch.no_grad():
            y = model(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        # Enhancing a dark gray patch should brighten it
        assert float(y.mean()) > float(x.mean())
