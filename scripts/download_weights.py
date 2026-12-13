"""Download official CVPR 2026 Multinex & Multinex-Nano pretrained checkpoints."""

from __future__ import annotations

from multinex_studio.core.checkpoints import CHECKPOINT_REGISTRY, download_checkpoint


def main() -> None:
    print("Downloading official Multinex (CVPR 2026) pretrained checkpoints...")
    for key, spec in CHECKPOINT_REGISTRY.items():
        path = download_checkpoint(key)
        size_kb = path.stat().st_size / 1024.0
        print(f"  [OK] {key:<22} | {spec.approx_params:>4} | {size_kb:6.1f} KB -> {path}")


if __name__ == "__main__":
    main()
