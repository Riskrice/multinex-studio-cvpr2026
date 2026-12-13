"""End-to-end tests for the Multinex Studio FastAPI endpoints."""

from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from multinex_studio.api.app import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert len(data["models"]) >= 4


def test_enhance_uploaded_image_with_trace() -> None:
    arr = np.full((64, 80, 3), 25, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/enhance",
        files={"file": ("dark.png", buf, "image/png")},
        data={
            "model": "nano_noref",
            "backend": "pytorch",
            "strength": "1.0",
            "include_trace": "true",
            "include_baselines": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enhanced_image"].startswith("data:image/png;base64,")
    assert body["metrics"]["luminance_gain"] > 1.2
    assert body["trace"] is not None
    assert "rec709" in body["trace"]["illum_priors"]
    assert "Cb" in body["trace"]["chroma_priors"]
    assert "clahe" in body["baselines"]
