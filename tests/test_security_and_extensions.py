"""Security guardrails, 8x Self-Ensemble TTA, NIQE, WebP payload, and Batch CLI tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from multinex_studio.api.app import app
from multinex_studio.cli import app as cli_app
from multinex_studio.metrics.niqe import compute_niqe
from multinex_studio.pipeline.engine import MultinexEngine

client = TestClient(app)
runner = CliRunner()


def _make_png_bytes(h: int = 96, w: int = 128, val: int = 30) -> io.BytesIO:
    arr = np.full((h, w, 3), val, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_api_rejects_out_of_bounds_parameters() -> None:
    resp = client.post(
        "/api/enhance",
        files={"file": ("dark.png", _make_png_bytes(), "image/png")},
        data={"model": "nano_lolv1", "max_side": "99999"},
    )
    assert resp.status_code == 422

    resp2 = client.post(
        "/api/enhance",
        files={"file": ("dark.png", _make_png_bytes(), "image/png")},
        data={"model": "nano_lolv1", "strength": "5.0"},
    )
    assert resp2.status_code == 422

    resp3 = client.post(
        "/api/enhance",
        files={"file": ("empty.png", io.BytesIO(b""), "image/png")},
        data={"model": "nano_lolv1"},
    )
    assert resp3.status_code == 400


def test_api_uses_webp_for_trace_and_baselines() -> None:
    resp = client.post(
        "/api/enhance",
        files={"file": ("dark.png", _make_png_bytes(192, 192, 35), "image/png")},
        data={
            "model": "nano_lolv1",
            "backend": "pytorch",
            "include_trace": "true",
            "include_baselines": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enhanced_image"].startswith("data:image/png;base64,")
    assert body["trace"]["illum_priors"]["rec709"].startswith("data:image/webp;base64,")
    assert body["baselines"]["clahe"]["image"].startswith("data:image/webp;base64,")


def test_self_ensemble_tta_and_niqe() -> None:
    engine = MultinexEngine("nano_lolv1", device="cpu", auto_download=True)
    rng = np.random.default_rng(12)
    img = rng.uniform(0.03, 0.25, size=(192, 192, 3)).astype(np.float32)

    res_single = engine.enhance(img, backend="pytorch", self_ensemble=False)
    res_tta = engine.enhance(img, backend="pytorch", self_ensemble=True)

    assert res_tta.enhanced_rgb.shape == img.shape
    assert np.isfinite(res_tta.enhanced_rgb).all()
    assert float(res_tta.enhanced_rgb.mean()) > float(img.mean())

    niqe_val = compute_niqe(res_single.enhanced_rgb)
    assert np.isfinite(niqe_val) and niqe_val > 0.0


def test_cli_batch_enhance_dir(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    for i in range(2):
        Image.fromarray(np.full((64, 64, 3), 25 + i * 10, dtype=np.uint8)).save(in_dir / f"img_{i}.png")

    result = runner.invoke(
        cli_app,
        ["enhance-dir", str(in_dir), str(out_dir), "-m", "nano_lolv1", "-b", "onnx"],
    )
    assert result.exit_code == 0
    assert len(list(out_dir.glob("*.png"))) == 2
