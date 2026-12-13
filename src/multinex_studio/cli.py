"""Multinex Studio Command-Line Interface (Single Image, Batch Dir, Video, ONNX, Train, Serve)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import typer
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from multinex_studio.core.checkpoints import CHECKPOINT_REGISTRY, download_checkpoint
from multinex_studio.pipeline.engine import MultinexEngine, load_rgb_image, save_rgb_image
from multinex_studio.pipeline.onnx_runtime import benchmark_pytorch_vs_onnx, export_to_onnx
from multinex_studio.pipeline.train import IMAGE_EXTS, train_from_yaml

app = typer.Typer(
    name="multinex",
    help="Multinex Studio (CVPR 2026) — Low-Light Image & Video Enhancement CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command("download-weights")
def cmd_download_weights(
    model: str | None = typer.Option(None, help="Specific checkpoint key, or omit for all."),
    force: bool = typer.Option(False, help="Re-download even if cached."),
) -> None:
    """Download official CVPR 2026 pretrained checkpoints into weights/."""
    keys = [model] if model else list(CHECKPOINT_REGISTRY.keys())
    for k in keys:
        path = download_checkpoint(k, force=force)
        size_kb = path.stat().st_size / 1024.0
        console.print(f"[green]✓[/green] {k:<22} -> {path} ({size_kb:.1f} KB)")


@app.command("enhance")
def cmd_enhance(
    input_path: Path = typer.Argument(..., exists=True, help="Path to low-light input image."),
    output_path: Path = typer.Option(Path("enhanced.png"), "-o", "--output", help="Output path."),
    model: str = typer.Option("multinex_lolv1", "-m", "--model", help="Checkpoint key."),
    backend: str = typer.Option("pytorch", "-b", "--backend", help="pytorch or onnx."),
    strength: float = typer.Option(1.0, "-s", "--strength", help="Enhancement blend [0.0 - 1.5]."),
    tta: bool = typer.Option(False, "--tta", help="Enable 8x geometric Self-Ensemble (TTA)."),
    tiled: bool | None = typer.Option(None, "--tiled/--no-tiled", help="Force 4K tiling."),
) -> None:
    """Enhance a low-light image using Multinex or Multinex-Nano."""
    engine = MultinexEngine(checkpoint_key=model)
    rgb = load_rgb_image(input_path)
    res = engine.enhance(
        rgb,
        backend=backend,  # type: ignore[arg-type]
        strength=strength,
        use_tiling=tiled,
        self_ensemble=tta,
    )
    save_rgb_image(res.enhanced_rgb, output_path)

    table = Table(title=f"Multinex Enhancement · {engine.spec.display_name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Output", str(output_path))
    table.add_row("Backend", f"{res.backend}{' · 8×TTA' if tta else ''}{' · Tiled' if res.tiled else ''}")
    table.add_row("Parameters", f"{res.params_count:,}")
    table.add_row("Latency", f"{res.latency_ms:.2f} ms")
    table.add_row("Luminance Gain", f"{res.metrics.luminance_gain:.2f}×")
    table.add_row("Entropy", f"{res.metrics.entropy:.3f} bits")
    if res.metrics.niqe is not None:
        table.add_row("NIQE (lower better)", f"{res.metrics.niqe:.3f}")
    table.add_row("LOE (lower better)", f"{res.metrics.loe:.1f}")
    console.print(table)


@app.command("enhance-dir")
def cmd_enhance_dir(
    input_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of low-light images."),
    output_dir: Path = typer.Argument(..., help="Destination folder."),
    model: str = typer.Option("nano_lolv1", "-m", "--model", help="Checkpoint key."),
    backend: str = typer.Option("onnx", "-b", "--backend", help="pytorch or onnx."),
    strength: float = typer.Option(1.0, "-s", "--strength", help="Enhancement strength."),
    tta: bool = typer.Option(False, "--tta", help="Enable 8x geometric Self-Ensemble."),
) -> None:
    """Batch-enhance an entire folder of low-light images."""
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        console.print(f"[yellow]No images found in {input_dir}[/yellow]")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    engine = MultinexEngine(checkpoint_key=model)
    latencies: list[float] = []

    with Progress() as progress:
        task = progress.add_task(f"Enhancing ({engine.spec.display_name})…", total=len(files))
        for img_path in files:
            rgb = load_rgb_image(img_path)
            res = engine.enhance(rgb, backend=backend, strength=strength, self_ensemble=tta)  # type: ignore[arg-type]
            save_rgb_image(res.enhanced_rgb, output_dir / f"{img_path.stem}.png")
            latencies.append(res.latency_ms)
            progress.advance(task)

    console.print(
        f"[green]✓ Enhanced {len(files)} images[/green] -> {output_dir} "
        f"(mean {float(np.mean(latencies)):.1f} ms/image)"
    )


@app.command("enhance-video")
def cmd_enhance_video(
    input_video: Path = typer.Argument(..., exists=True, help="Input low-light video file."),
    output_video: Path = typer.Option(Path("enhanced.mp4"), "-o", "--output", help="Output MP4 path."),
    model: str = typer.Option("nano_lolv1", "-m", "--model", help="Checkpoint key (nano_lolv1 recommended for speed)."),
    backend: str = typer.Option("onnx", "-b", "--backend", help="pytorch or onnx."),
    strength: float = typer.Option(1.0, "-s", "--strength", help="Enhancement strength."),
    max_frames: int = typer.Option(0, help="Optional frame cap (0 = process full video)."),
) -> None:
    """Enhance a low-light video frame-by-frame using Multinex ONNX Runtime."""
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        console.print(f"[red]Failed to open video: {input_video}[/red]")
        raise typer.Exit(code=1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames > 0:
        total = min(total, max_frames) if total > 0 else max_frames

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    engine = MultinexEngine(checkpoint_key=model)
    t0 = time.perf_counter()
    processed = 0

    with Progress() as progress:
        task = progress.add_task("Enhancing video frames…", total=total or None)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            out = engine.enhance(rgb, backend=backend, strength=strength).enhanced_rgb  # type: ignore[arg-type]
            out_bgr = cv2.cvtColor(
                np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR
            )
            writer.write(out_bgr)
            processed += 1
            progress.advance(task)
            if max_frames > 0 and processed >= max_frames:
                break

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0
    console.print(
        f"[green]✓ Enhanced {processed} frames[/green] -> {output_video} "
        f"({processed / max(elapsed, 1e-6):.2f} FPS)"
    )


@app.command("export-onnx")
def cmd_export_onnx(
    model: str = typer.Option("multinex_lolv1", "-m", "--model", help="Checkpoint key."),
    height: int = typer.Option(512, help="Benchmark height."),
    width: int = typer.Option(512, help="Benchmark width."),
) -> None:
    """Export a Multinex checkpoint to ONNX and benchmark PyTorch vs ONNX Runtime."""
    engine = MultinexEngine(checkpoint_key=model)
    onnx_file = export_to_onnx(engine.model, engine.onnx_path)
    bench = benchmark_pytorch_vs_onnx(
        engine.model, onnx_file, model_name=engine.spec.display_name, resolution=(height, width)
    )
    table = Table(title="PyTorch vs ONNX Runtime Benchmark")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Model", bench.model_name)
    table.add_row("ONNX File", f"{onnx_file} ({bench.onnx_size_kb:.1f} KB)")
    table.add_row("Resolution", f"{height}×{width}")
    table.add_row("PyTorch CPU", f"{bench.pytorch_ms:.2f} ms")
    table.add_row("ONNX Runtime CPU", f"{bench.onnx_ms:.2f} ms")
    table.add_row("Speedup", f"{bench.speedup:.2f}×")
    table.add_row("Max Abs Diff", f"{bench.max_abs_diff:.2e}")
    console.print(table)


@app.command("train")
def cmd_train(
    config: Path = typer.Argument(Path("configs/train_default.yaml"), exists=True),
) -> None:
    """Train or fine-tune Multinex from a YAML configuration."""
    summary = train_from_yaml(config)
    console.print(f"[green]Training complete.[/green] Best PSNR: {summary['best_val_psnr']} dB")


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
) -> None:
    """Launch the Apple-grade Multinex Studio Web App & REST API."""
    import uvicorn

    console.print(f"[bold cyan]Multinex Studio[/bold cyan] running at http://{host}:{port}")
    uvicorn.run("multinex_studio.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
