# Multinex (CVPR 2026) — Self-Contained Google Colab GPU Benchmark & Ablation Runner
import json
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "scikit-image", "onnx", "onnxruntime"]
)

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
print(f"[ENV] Device={DEVICE} ({GPU_NAME}) | PyTorch={torch.__version__}")

ROOT = Path("/content/multinex_run")
DATA_ROOT = ROOT / "LOL-v1"
WEIGHTS_DIR = ROOT / "weights"
ROOT.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "MultinexStudio/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        dest.write_bytes(r.read())
    return dest


def download_lolv1_split(url: str, split_name: str) -> Path:
    target = DATA_ROOT / split_name
    if (target / "low").exists() and len(list((target / "low").glob("*.png"))) > 0:
        print(f"[DATA] Cached {split_name}: {len(list((target / 'low').glob('*.png')))} pairs")
        return target
    zpath = DATA_ROOT / f"{split_name}.zip"
    print(f"[DATA] Downloading {split_name} ...")
    download_file(url, zpath)
    tmp = DATA_ROOT / f"_tmp_{split_name}"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(tmp)
    low_src = next(p for p in tmp.rglob("*") if p.is_dir() and p.name.lower() in ("low", "input") and any(p.glob("*.png")))
    high_src = next(p for p in tmp.rglob("*") if p.is_dir() and p.name.lower() in ("high", "target", "gt") and any(p.glob("*.png")))
    (target / "low").mkdir(parents=True, exist_ok=True)
    (target / "high").mkdir(parents=True, exist_ok=True)
    for f in sorted(low_src.glob("*.png")):
        shutil.copy2(f, target / "low" / f.name)
    for f in sorted(high_src.glob("*.png")):
        shutil.copy2(f, target / "high" / f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    zpath.unlink(missing_ok=True)
    print(f"[DATA] Extracted {split_name}: {len(list((target / 'low').glob('*.png')))} pairs")
    return target


OUR485 = download_lolv1_split("https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/train.zip", "our485")
EVAL15 = download_lolv1_split("https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/test.zip", "eval15")


# -------------------- Exact Multinex (CVPR 2026) Architecture --------------------
class IlluminationExtractor(nn.Module):
    def __init__(self, use_flags=None, eps=1e-6):
        super().__init__()
        default = dict(mean=True, rec709=True, vmax=True, lightness=True, ycgco=True, l2norm=True)
        self.use = default if use_flags is None else {**default, **use_flags}
        self.eps = eps
        self.register_buffer("w_rec709", torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1))
        self.register_buffer("w_ycgco", torch.tensor([0.25, 0.5, 0.25]).view(1, 3, 1, 1))
        self.order = [k for k in default if self.use.get(k, False)]

    def forward(self, x):
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        maps = []
        if self.use.get("mean"):
            maps.append((r + g + b) / 3.0)
        if self.use.get("rec709"):
            maps.append((x * self.w_rec709).sum(1, keepdim=True))
        if self.use.get("vmax"):
            maps.append(torch.maximum(r, torch.maximum(g, b)))
        if self.use.get("lightness"):
            maps.append(0.5 * (torch.maximum(r, torch.maximum(g, b)) + torch.minimum(r, torch.minimum(g, b))))
        if self.use.get("ycgco"):
            maps.append((x * self.w_ycgco).sum(1, keepdim=True))
        if self.use.get("l2norm"):
            maps.append(torch.sqrt(r * r + g * g + b * b + self.eps))
        return torch.cat(maps, dim=1)


class ChrominanceExtractor(nn.Module):
    def __init__(self, use_flags=None, eps=1e-6):
        super().__init__()
        default = dict(yuv_uv=True, ycbcr_cbcr=True, opponent=True, chroma_rg=True, hsv_s=True)
        self.use = default if use_flags is None else {**default, **use_flags}
        self.eps = eps
        self.register_buffer("yuv_U", torch.tensor([-0.14713, -0.28886, 0.436]).view(1, 3, 1, 1))
        self.register_buffer("yuv_V", torch.tensor([0.61500, -0.51499, -0.10001]).view(1, 3, 1, 1))
        self.register_buffer("ycbcr_Cb", torch.tensor([-0.168736, -0.331264, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("ycbcr_Cr", torch.tensor([0.5, -0.418688, -0.081312]).view(1, 3, 1, 1))
        self.register_buffer("opp_O1", torch.tensor([1.0, -1.0, 0.0]).view(1, 3, 1, 1) / (2.0**0.5))
        self.register_buffer("opp_O2", torch.tensor([1.0, 1.0, -2.0]).view(1, 3, 1, 1) / (6.0**0.5))

    def forward(self, x):
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        maps = []
        if self.use.get("yuv_uv"):
            maps += [(x * self.yuv_U).sum(1, keepdim=True), (x * self.yuv_V).sum(1, keepdim=True)]
        if self.use.get("ycbcr_cbcr"):
            maps += [(x * self.ycbcr_Cb).sum(1, keepdim=True), (x * self.ycbcr_Cr).sum(1, keepdim=True)]
        if self.use.get("opponent"):
            maps += [(x * self.opp_O1).sum(1, keepdim=True), (x * self.opp_O2).sum(1, keepdim=True)]
        if self.use.get("chroma_rg"):
            d = (r + g + b).clamp_min(self.eps)
            maps += [r / d, g / d]
        if self.use.get("hsv_s"):
            mx = torch.maximum(r, torch.maximum(g, b))
            mn = torch.minimum(r, torch.minimum(g, b))
            maps.append((mx - mn) / mx.clamp_min(self.eps))
        return torch.cat(maps, dim=1)


class LayerNormalization(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        h = max(1, ch // r)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(ch, h)
        self.fc2 = nn.Linear(h, ch)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = torch.tanh(self.fc2(F.relu(self.fc1(self.pool(x).reshape(b, c))))).reshape(b, c, 1, 1)
        return x * y


class MSEFBlock(nn.Module):
    def __init__(self, ch, r=16, use_ln=True):
        super().__init__()
        self.use_ln = use_ln
        if use_ln:
            self.layer_norm = LayerNormalization(ch)
        self.depthwise_conv = nn.Conv2d(ch, ch, 3, padding=1, groups=ch)
        self.se_attn = SEBlock(ch, r)

    def forward(self, x):
        f = self.layer_norm(x) if self.use_ln else x
        return (self.depthwise_conv(f) * self.se_attn(f)) + x


class DWSeparableConv(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in, 3, 1, 1, groups=c_in, bias=False)
        self.pw = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class MultinexNet(nn.Module):
    def __init__(self, channels=39, depth=3, reduction=8, nano=False, use_attn=True, illum_flags=None, chroma_flags=None):
        super().__init__()
        self.nano = nano
        self.use_attn = use_attn
        self.illum_extractor = IlluminationExtractor(illum_flags)
        self.chroma_extractor = ChrominanceExtractor(chroma_flags)
        with torch.no_grad():
            d = torch.zeros(1, 3, 8, 8)
            k_l = self.illum_extractor(d).shape[1]
            k_c = self.chroma_extractor(d).shape[1]
        self.K_L, self.K_C, self.C = k_l, k_c, channels
        self.illum_stem = nn.Conv2d(k_l, channels, 1)
        self.chroma_stem = nn.Conv2d(k_c, channels, 1)
        self.illum_att = nn.Conv2d(k_l, k_l, 7, 1, 3, groups=k_l)
        self.chroma_att = nn.Conv2d(k_c, k_c, 7, 1, 3, groups=k_c)
        self.illum_att_proj = nn.Conv2d(k_l, channels, 1)
        self.chroma_att_proj = nn.Conv2d(k_c, channels, 1)

        def make_blk():
            if nano:
                return nn.Sequential(DWSeparableConv(channels, channels), MSEFBlock(channels, reduction, use_ln=False))
            return nn.Sequential(MSEFBlock(channels, reduction, True), DWSeparableConv(channels, channels), MSEFBlock(channels, reduction, True))

        if not nano:
            self.illum_pre_seq = nn.Sequential(*[make_blk() for _ in range(depth)])
            self.chroma_pre_seq = nn.Sequential(*[make_blk() for _ in range(depth)])
        self.illum_mid_seq = nn.Sequential(*[make_blk() for _ in range(depth)])
        self.chroma_mid_seq = nn.Sequential(*[make_blk() for _ in range(depth)])
        self.head_luma = nn.Conv2d(channels, 1, 1)
        self.head_chroma = nn.Conv2d(channels, 3, 1)

    def forward(self, x):
        ls, cs = self.illum_extractor(x), self.chroma_extractor(x)
        fl, fc = self.illum_stem(ls), self.chroma_stem(cs)
        if not self.nano:
            fl, fc = self.illum_pre_seq(fl), self.chroma_pre_seq(fc)
        if self.use_attn:
            fl = fl * torch.sigmoid(self.illum_att_proj(self.illum_att(ls)))
            fc = fc * torch.sigmoid(self.chroma_att_proj(self.chroma_att(cs)))
        fl, fc = self.illum_mid_seq(fl), self.chroma_mid_seq(fc)
        return self.head_chroma(fc) * self.head_luma(fl) + x

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


OPT_ILLUM = dict(mean=False, rec709=True, vmax=True, lightness=True, ycgco=False, l2norm=True)
OPT_CHROMA = dict(yuv_uv=False, ycbcr_cbcr=True, opponent=False, chroma_rg=True, hsv_s=True)
SINGLE_ILLUM = dict(mean=False, rec709=True, vmax=False, lightness=False, ycgco=False, l2norm=False)
SINGLE_CHROMA = dict(yuv_uv=False, ycbcr_cbcr=False, opponent=False, chroma_rg=False, hsv_s=True)


def load_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def run_model_rgb(model, rgb: np.ndarray, tta: bool = False) -> np.ndarray:
    def _one(arr):
        t = torch.from_numpy(np.transpose(np.ascontiguousarray(arr), (2, 0, 1))[None]).to(DEVICE)
        with torch.no_grad():
            y = model(t)[0].clamp(0, 1).cpu().numpy()
        return np.transpose(y, (1, 2, 0))

    if not tta:
        return _one(rgb)
    acc = np.zeros_like(rgb, dtype=np.float32)
    for hf in (False, True):
        for vf in (False, True):
            for rot in (False, True):
                a = rgb[:, ::-1] if hf else rgb
                a = a[::-1, :] if vf else a
                a = np.rot90(a, 1) if rot else a
                o = _one(a)
                o = np.rot90(o, 3) if rot else o
                o = o[::-1, :] if vf else o
                o = o[:, ::-1] if hf else o
                acc += o
    return np.clip(acc / 8.0, 0.0, 1.0)


# -------------------- 1. Official CVPR 2026 Table 1 on GPU (LOL-v1 eval15) --------------------
BASE_W = "https://raw.githubusercontent.com/albrateanu/multinex/main/pretrained_weights"
eval_pairs = [(load_rgb(p), load_rgb(EVAL15 / "high" / p.name)) for p in sorted((EVAL15 / "low").glob("*.png"))]

table1 = []
for name, fname, m in [
    ("Multinex (45K) · LOL-v1", "Multinex_LOL-v1.pth", MultinexNet(39, 3, 8, False, True, OPT_ILLUM, OPT_CHROMA)),
    ("Multinex-Nano (0.7K) · LOL-v1", "Multinex-Nano_LOL-v1.pth", MultinexNet(3, 1, 3, True, True, OPT_ILLUM, OPT_CHROMA)),
]:
    wpath = download_file(f"{BASE_W}/{fname}", WEIGHTS_DIR / fname)
    raw = torch.load(wpath, map_location="cpu", weights_only=False)
    sd = raw.get("params", raw)
    m.load_state_dict(sd, strict=True)
    m.to(DEVICE).eval()
    _ = run_model_rgb(m, eval_pairs[0][0], tta=False)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    for tta in (False, True):
        psnrs, ssims, des, lats = [], [], [], []
        for low, gt in eval_pairs:
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = run_model_rgb(m, low, tta=tta)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            psnrs.append(float(peak_signal_noise_ratio(gt, pred, data_range=1.0)))
            ssims.append(float(structural_similarity(gt, pred, data_range=1.0, channel_axis=2, win_size=7)))
            des.append(float(np.mean(deltaE_ciede2000(rgb2lab(gt), rgb2lab(pred)))))
        row = {
            "model": name + (" + 8x TTA" if tta else ""),
            "params": m.param_count(),
            "psnr": round(float(np.mean(psnrs)), 2),
            "ssim": round(float(np.mean(ssims)), 4),
            "delta_e2000": round(float(np.mean(des)), 2),
            "gpu_ms": round(float(np.mean(lats)), 2),
        }
        table1.append(row)
        print(f"[TABLE1] {row['model']:<40} | Params: {row['params']:>6,} | PSNR: {row['psnr']:5.2f} dB | SSIM: {row['ssim']:.4f} | dE00: {row['delta_e2000']:5.2f} | GPU: {row['gpu_ms']:6.2f} ms")


# -------------------- 2. Full GPU Multi-Prior Ablation Training (our485 -> eval15) --------------------
class PairedDS(Dataset):
    def __init__(self, root: Path, patch=256):
        self.pairs = [(p, root / "high" / p.name) for p in sorted((root / "low").glob("*.png"))]
        self.patch = patch

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        low, high = load_rgb(self.pairs[i][0]), load_rgb(self.pairs[i][1])
        h, w, _ = low.shape
        y0, x0 = random.randint(0, h - self.patch), random.randint(0, w - self.patch)
        low = low[y0 : y0 + self.patch, x0 : x0 + self.patch]
        high = high[y0 : y0 + self.patch, x0 : x0 + self.patch]
        if random.random() < 0.5:
            low, high = np.ascontiguousarray(low[:, ::-1]), np.ascontiguousarray(high[:, ::-1])
        if random.random() < 0.5:
            low, high = np.ascontiguousarray(low[::-1, :]), np.ascontiguousarray(high[::-1, :])
        k = random.randint(0, 3)
        if k:
            low, high = np.ascontiguousarray(np.rot90(low, k)), np.ascontiguousarray(np.rot90(high, k))
        return torch.from_numpy(np.transpose(low, (2, 0, 1))), torch.from_numpy(np.transpose(high, (2, 0, 1)))


def ssim_loss(pred, target):
    pred, target = pred.clamp(0, 1), target.clamp(0, 1)
    c1, c2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(pred, 7, 1, 3)
    mu_y = F.avg_pool2d(target, 7, 1, 3)
    sx = (F.avg_pool2d(pred * pred, 7, 1, 3) - mu_x * mu_x).clamp_min(0)
    sy = (F.avg_pool2d(target * target, 7, 1, 3) - mu_y * mu_y).clamp_min(0)
    sxy = F.avg_pool2d(pred * target, 7, 1, 3) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sx + sy + c2))
    return 1.0 - ssim_map.mean()


EPOCHS = 20 if DEVICE == "cuda" else 3
train_loader = DataLoader(PairedDS(OUR485, patch=256), batch_size=8, shuffle=True, num_workers=2, pin_memory=(DEVICE == "cuda"))

ablation_specs = [
    ("Full Multinex (45K · Optimal Priors + Attn)", MultinexNet(39, 3, 8, False, True, OPT_ILLUM, OPT_CHROMA)),
    ("No Prior-Guided Attention", MultinexNet(39, 3, 8, False, False, OPT_ILLUM, OPT_CHROMA)),
    ("Single-Prior Baseline (Rec.709 + S)", MultinexNet(39, 3, 8, False, True, SINGLE_ILLUM, SINGLE_CHROMA)),
    ("Multinex-Nano (0.7K Ultra-Micro)", MultinexNet(3, 1, 3, True, True, OPT_ILLUM, OPT_CHROMA)),
]

ablation_out = {}
histories = {}
for name, model in ablation_specs:
    torch.manual_seed(100)
    np.random.seed(100)
    random.seed(100)
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=8e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(train_loader), eta_min=1e-6)
    best_psnr, best_ssim = 0.0, 0.0
    hist = []
    t0 = time.perf_counter()
    for ep in range(1, EPOCHS + 1):
        model.train()
        for low, high in train_loader:
            low, high = low.to(DEVICE, non_blocking=True), high.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(low)
            loss = F.mse_loss(pred, high) + 0.2 * ssim_loss(pred, high)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        ps, ss = [], []
        for l_img, g_img in eval_pairs:
            pr = run_model_rgb(model, l_img, tta=False)
            ps.append(float(peak_signal_noise_ratio(g_img, pr, data_range=1.0)))
            ss.append(float(structural_similarity(g_img, pr, data_range=1.0, channel_axis=2, win_size=7)))
        vp, vs = float(np.mean(ps)), float(np.mean(ss))
        hist.append((ep, vp, vs))
        if vp > best_psnr:
            best_psnr, best_ssim = vp, vs
    secs = round(time.perf_counter() - t0, 1)
    ablation_out[name] = {
        "params": model.param_count(),
        "best_val_psnr": round(best_psnr, 2),
        "best_val_ssim": round(best_ssim, 4),
        "train_seconds": secs,
    }
    histories[name] = hist
    print(f"[ABLATION] {name:<44} | Params: {model.param_count():>6,} | Best PSNR: {best_psnr:5.2f} dB | SSIM: {best_ssim:.4f} | {secs}s")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=120)
for name, hist in histories.items():
    eps = [h[0] for h in hist]
    ax1.plot(eps, [h[1] for h in hist], marker="o", ms=3, label=f"{name} ({ablation_out[name]['best_val_psnr']} dB)")
    ax2.plot(eps, [h[2] for h in hist], marker="o", ms=3, label=name)
ax1.set_title("LOL-v1 eval15 PSNR (GPU Trained Ablation)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("PSNR (dB)")
ax1.grid(alpha=0.25)
ax1.legend(fontsize=8)
ax2.set_title("LOL-v1 eval15 SSIM (GPU Trained Ablation)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("SSIM")
ax2.grid(alpha=0.25)
ax2.legend(fontsize=8)
plt.tight_layout()
plt.show()

report = {
    "device": f"{DEVICE} ({GPU_NAME})",
    "epochs": EPOCHS,
    "table1_gpu_eval15": table1,
    "gpu_trained_ablation": ablation_out,
}
print("COLAB_GPU_REPORT_JSON_START")
print(json.dumps(report, indent=2))
print("COLAB_GPU_REPORT_JSON_END")
