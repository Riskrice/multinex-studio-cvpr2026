"""Download the official LOL-v1 eval15 real-camera test set and NIQE parameters.

Sources:
  - LOL-v1 eval15 (15 real paired low/normal camera photographs):
    https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/test.zip
  - NIQE PRIS reference parameters (CVPR 2026 Multinex evaluation protocol):
    https://raw.githubusercontent.com/albrateanu/multinex/main/Enhancement/niqe_pris_params.npz
"""

from __future__ import annotations

import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_LOL_DIR = REPO_ROOT / "data" / "LOL-v1" / "eval15"
SAMPLES_DIR = REPO_ROOT / "assets" / "samples"
NIQE_PARAMS_PATH = REPO_ROOT / "src" / "multinex_studio" / "metrics" / "niqe_pris_params.npz"

LOL_EVAL_ZIP_URL = "https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/test.zip"
NIQE_PARAMS_URL = (
    "https://raw.githubusercontent.com/albrateanu/multinex/main/Enhancement/niqe_pris_params.npz"
)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "MultinexStudio/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def download_niqe_params(force: bool = False) -> Path:
    if NIQE_PARAMS_PATH.exists() and not force:
        return NIQE_PARAMS_PATH
    _download(NIQE_PARAMS_URL, NIQE_PARAMS_PATH)
    print(f"[OK] Downloaded NIQE PRIS params -> {NIQE_PARAMS_PATH}")
    return NIQE_PARAMS_PATH


def download_lolv1_eval15(force: bool = False) -> Path:
    low_dir = DATA_LOL_DIR / "low"
    high_dir = DATA_LOL_DIR / "high"
    if low_dir.exists() and len(list(low_dir.glob("*.png"))) >= 15 and not force:
        print(f"[OK] Official LOL-v1 eval15 already cached at {DATA_LOL_DIR}")
        return DATA_LOL_DIR

    tmp_zip = REPO_ROOT / "data" / "LOL-v1" / "eval15_test.zip"
    print("Downloading official LOL-v1 eval15 (10.9 MB) from HuggingFace...")
    _download(LOL_EVAL_ZIP_URL, tmp_zip)

    extract_tmp = REPO_ROOT / "data" / "LOL-v1" / "_tmp_extract"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(extract_tmp)

    # Locate low/input and high/target folders flexibly
    found_low = None
    found_high = None
    for p in extract_tmp.rglob("*"):
        if p.is_dir():
            name = p.name.lower()
            if name in ("low", "input") and any(p.glob("*.png")):
                found_low = p
            elif name in ("high", "target", "gt") and any(p.glob("*.png")):
                found_high = p

    if not found_low or not found_high:
        raise RuntimeError(f"Could not locate low/high directories inside {tmp_zip}")

    low_dir.mkdir(parents=True, exist_ok=True)
    high_dir.mkdir(parents=True, exist_ok=True)
    for img_path in sorted(found_low.glob("*.png")):
        shutil.copy2(img_path, low_dir / img_path.name)
    for img_path in sorted(found_high.glob("*.png")):
        shutil.copy2(img_path, high_dir / img_path.name)

    shutil.rmtree(extract_tmp, ignore_errors=True)
    tmp_zip.unlink(missing_ok=True)
    count = len(list(low_dir.glob("*.png")))
    print(f"[OK] Extracted {count} real LOL-v1 eval15 camera pairs into {DATA_LOL_DIR}")
    return DATA_LOL_DIR


def populate_studio_with_real_lolv1() -> None:
    """Copy 4 iconic real LOL-v1 eval15 scenes into assets/samples/ for the Apple Web Studio."""
    low_dir = DATA_LOL_DIR / "low"
    high_dir = DATA_LOL_DIR / "high"
    all_pngs = sorted(low_dir.glob("*.png"))
    if len(all_pngs) < 4:
        return

    # Pick 4 diverse real LOL-v1 scenes (classic benchmark images: e.g. 1, 22, 111, 748 if present)
    preferred = ["1.png", "22.png", "111.png", "748.png", "493.png", "547.png"]
    chosen = [low_dir / name for name in preferred if (low_dir / name).exists()]
    for p in all_pngs:
        if len(chosen) >= 4:
            break
        if p not in chosen:
            chosen.append(p)
    chosen = chosen[:4]

    titles = [
        ("LOL-v1 #1 · Real Indoor Bookshelf", "Official CVPR benchmark real camera low-light capture."),
        ("LOL-v1 #2 · Real Living Room", "Severe underexposure with natural shadow recovery test."),
        ("LOL-v1 #3 · Real Arcade / Hallway", "Mixed artificial lighting & specular highlight preservation."),
        ("LOL-v1 #4 · Real Stadium / Exterior", "Wide dynamic range & color fidelity benchmark scene."),
    ]

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, lp in enumerate(chosen):
        hp = high_dir / lp.name
        sid = f"lolv1_{lp.stem}"
        in_name = f"{sid}_low.png"
        gt_name = f"{sid}_gt.png"
        shutil.copy2(lp, SAMPLES_DIR / in_name)
        shutil.copy2(hp, SAMPLES_DIR / gt_name)
        with Image.open(lp) as im:
            w, h = im.size
        title, sub = titles[idx]
        manifest.append(
            {
                "id": sid,
                "title": title,
                "subtitle": sub,
                "input_file": in_name,
                "reference_file": gt_name,
                "width": w,
                "height": h,
                "dataset": "LOL-v1 eval15 (Real Camera)",
            }
        )

    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Updated Apple Web Studio filmstrip with {len(manifest)} real LOL-v1 eval15 scenes")


def main() -> None:
    download_niqe_params()
    download_lolv1_eval15()
    populate_studio_with_real_lolv1()


if __name__ == "__main__":
    main()
