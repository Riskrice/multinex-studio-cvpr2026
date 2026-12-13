"""Official CVPR 2026 Checkpoint Registry, Downloader, and Strict Loader."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch

from multinex_studio.core.multinex import _BaseMultinex, build_model_from_config

REPO_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_DIR = REPO_ROOT / "weights"
CONFIGS_DIR = REPO_ROOT / "configs"

_GITHUB_RAW_BASE = "https://raw.githubusercontent.com/albrateanu/multinex/main/pretrained_weights"


@dataclass(frozen=True)
class CheckpointSpec:
    key: str
    display_name: str
    variant: str
    config_file: str
    filename: str
    dataset: str
    approx_params: str
    description: str

    @property
    def url(self) -> str:
        return f"{_GITHUB_RAW_BASE}/{self.filename}"

    @property
    def local_path(self) -> Path:
        return WEIGHTS_DIR / self.filename

    @property
    def config_path(self) -> Path:
        return CONFIGS_DIR / self.config_file


CHECKPOINT_REGISTRY: dict[str, CheckpointSpec] = {
    "multinex_lolv1": CheckpointSpec(
        key="multinex_lolv1",
        display_name="Multinex (45K) · LOL-v1",
        variant="multinex",
        config_file="multinex_45k.yaml",
        filename="Multinex_LOL-v1.pth",
        dataset="LOL-v1",
        approx_params="45K",
        description="Lightweight Multi-Prior Retinex model trained on LOL-v1 paired low-light benchmark.",
    ),
    "multinex_lolv2_real": CheckpointSpec(
        key="multinex_lolv2_real",
        display_name="Multinex (45K) · LOL-v2 Real",
        variant="multinex",
        config_file="multinex_45k.yaml",
        filename="Multinex_LOL-v2-real.pth",
        dataset="LOL-v2-Real",
        approx_params="45K",
        description="Multinex (45K) trained on real-camera LOL-v2-Real pairs for natural exposure.",
    ),
    "multinex_noref": CheckpointSpec(
        key="multinex_noref",
        display_name="Multinex† (45K) · Universal No-Ref",
        variant="multinex",
        config_file="multinex_45k.yaml",
        filename="Multinex_dagger_NoRef.pth",
        dataset="General / No-Reference",
        approx_params="45K",
        description="Improved CVPR 2026 dagger checkpoint tuned for real-world wild low-light scenes.",
    ),
    "nano_lolv1": CheckpointSpec(
        key="nano_lolv1",
        display_name="Multinex-Nano (0.7K) · LOL-v1",
        variant="multinex_nano",
        config_file="multinex_nano_0.7k.yaml",
        filename="Multinex-Nano_LOL-v1.pth",
        dataset="LOL-v1",
        approx_params="0.7K",
        description="Ultra-micro 700-parameter Retinex enhancer running at sub-millisecond edge speeds.",
    ),
    "nano_noref": CheckpointSpec(
        key="nano_noref",
        display_name="Multinex-Nano† (0.7K) · Universal No-Ref",
        variant="multinex_nano",
        config_file="multinex_nano_0.7k.yaml",
        filename="Multinex-Nano_dagger_NoRef.pth",
        dataset="General / No-Reference",
        approx_params="0.7K",
        description="Ultra-micro dagger checkpoint optimized for wild real-world low-light enhancement.",
    ),
}


def download_checkpoint(key: str, force: bool = False) -> Path:
    """Download an official CVPR 2026 checkpoint into ``weights/`` if not cached."""
    if key not in CHECKPOINT_REGISTRY:
        raise KeyError(f"Unknown checkpoint key {key!r}. Available: {list(CHECKPOINT_REGISTRY)}")
    spec = CHECKPOINT_REGISTRY[key]
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if spec.local_path.exists() and not force:
        return spec.local_path

    req = urllib.request.Request(spec.url, headers={"User-Agent": "MultinexStudio/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    spec.local_path.write_bytes(data)
    return spec.local_path


def _extract_state_dict(raw_ckpt: object) -> dict[str, torch.Tensor]:
    if isinstance(raw_ckpt, dict):
        for candidate_key in ("params", "state_dict", "model_state_dict", "net_g", "model"):
            if candidate_key in raw_ckpt and isinstance(raw_ckpt[candidate_key], dict):
                raw_ckpt = raw_ckpt[candidate_key]
                break
        return {
            (k.removeprefix("module.")): v
            for k, v in raw_ckpt.items()
            if isinstance(v, torch.Tensor)
        }
    raise TypeError(f"Unsupported checkpoint payload type: {type(raw_ckpt)}")


def load_pretrained(
    key: str = "multinex_noref",
    device: str | None = None,
    auto_download: bool = True,
    strict: bool = True,
) -> tuple[_BaseMultinex, CheckpointSpec]:
    """Build the matching Multinex model and load its official CVPR 2026 weights."""
    if key not in CHECKPOINT_REGISTRY:
        raise KeyError(f"Unknown checkpoint key {key!r}. Available: {list(CHECKPOINT_REGISTRY)}")

    spec = CHECKPOINT_REGISTRY[key]
    if not spec.local_path.exists():
        if not auto_download:
            raise FileNotFoundError(
                f"Checkpoint {spec.local_path} not found. Run scripts/download_weights.py first."
            )
        download_checkpoint(key)

    model = build_model_from_config(spec.config_path)
    raw = torch.load(spec.local_path, map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(raw)
    model.load_state_dict(state_dict, strict=strict)

    target_device = torch.device(device or "cpu")
    model.to(target_device).eval()
    return model, spec
