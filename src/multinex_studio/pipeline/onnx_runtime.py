"""ONNX Export, Graph Verification, and ONNX Runtime CPU Acceleration."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from multinex_studio.core.multinex import _BaseMultinex


@dataclass
class OnnxBenchmarkResult:
    model_name: str
    resolution: tuple[int, int]
    pytorch_ms: float
    onnx_ms: float
    speedup: float
    max_abs_diff: float
    mean_abs_diff: float
    onnx_size_kb: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["resolution"] = f"{self.resolution[0]}x{self.resolution[1]}"
        return d


def export_to_onnx(
    model: _BaseMultinex,
    output_path: str | Path,
    opset: int = 17,
    sample_hw: tuple[int, int] = (256, 256),
    verify: bool = True,
) -> Path:
    """Export a Multinex model to ONNX with dynamic batch/height/width axes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    dummy = torch.rand(1, 3, sample_hw[0], sample_hw[1], dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            dummy,
            str(out),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["low_light_rgb"],
            output_names=["enhanced_rgb"],
            dynamic_axes={
                "low_light_rgb": {0: "batch", 2: "height", 3: "width"},
                "enhanced_rgb": {0: "batch", 2: "height", 3: "width"},
            },
            dynamo=False,
        )

    if verify:
        onnx_model = onnx.load(str(out))
        onnx.checker.check_model(onnx_model)

    return out


class OnnxMultinexSession:
    """High-throughput ONNX Runtime CPU inference wrapper for Multinex."""

    def __init__(self, onnx_path: str | Path, intra_op_threads: int = 0) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def run_nchw(self, x: np.ndarray) -> np.ndarray:
        """Run inference on a float32 NCHW array in [0, 1]."""
        arr = np.ascontiguousarray(x, dtype=np.float32)
        return self.session.run([self.output_name], {self.input_name: arr})[0]


def benchmark_pytorch_vs_onnx(
    model: _BaseMultinex,
    onnx_path: str | Path,
    model_name: str = "Multinex",
    resolution: tuple[int, int] = (512, 512),
    warmup: int = 2,
    runs: int = 8,
) -> OnnxBenchmarkResult:
    """Benchmark PyTorch CPU vs ONNX Runtime latency and verify numerical parity."""
    h, w = resolution
    model_cpu = model.to("cpu").eval()
    session = OnnxMultinexSession(onnx_path)

    rng = np.random.default_rng(42)
    x_np = rng.uniform(0.0, 0.35, size=(1, 3, h, w)).astype(np.float32)
    x_pt = torch.from_numpy(x_np)

    # Parity check
    with torch.no_grad():
        y_pt = model_cpu(x_pt).numpy()
    y_ort = session.run_nchw(x_np)
    diff = np.abs(y_pt - y_ort)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_cpu(x_pt)
            _ = session.run_nchw(x_np)

    # Measure PyTorch
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            _ = model_cpu(x_pt)
    pt_ms = (time.perf_counter() - t0) * 1000.0 / runs

    # Measure ONNX Runtime
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = session.run_nchw(x_np)
    ort_ms = (time.perf_counter() - t0) * 1000.0 / runs

    return OnnxBenchmarkResult(
        model_name=model_name,
        resolution=resolution,
        pytorch_ms=round(pt_ms, 2),
        onnx_ms=round(ort_ms, 2),
        speedup=round(pt_ms / max(ort_ms, 1e-6), 3),
        max_abs_diff=float(diff.max()),
        mean_abs_diff=float(diff.mean()),
        onnx_size_kb=round(Path(onnx_path).stat().st_size / 1024.0, 2),
    )
