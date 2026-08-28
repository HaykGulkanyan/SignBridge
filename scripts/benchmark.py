"""Benchmark per-window inference latency on CPU and GPU.

    python scripts\\benchmark.py                    # newest exported run
    python scripts\\benchmark.py --run runs\\20260723-1200

Measures the TorchScript export (what realtime inference uses) and the ONNX
export under onnxruntime, batch size 1 — the realtime case. The spec's
end-to-end budget (sign completion -> gloss event) is 300 ms on laptop CPU;
the classifier window is the dominant compute step, so its CPU latency must
stay well under that.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate import newest_run

WARMUP = 20
RUNS = 200
E2E_BUDGET_MS = 300.0


def timed_ms(fn, runs: int = RUNS) -> tuple[float, float]:
    """Return (median, p95) latency of fn() in milliseconds."""
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    samples.sort()
    return statistics.median(samples), samples[int(len(samples) * 0.95)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=None, help="run directory")
    args = parser.parse_args()

    run_dir = args.run or newest_run()
    export_dir = run_dir / "export" if run_dir else None
    if export_dir is None or not (export_dir / "model_ts.pt").exists():
        print("[FAIL] No export found — run scripts\\export_model.py first.")
        return 1

    with (export_dir / "export.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    seq_len, feat = int(meta["sequence_length"]), int(meta["feature_dim"])
    example = torch.randn(1, seq_len, feat)

    results: dict[str, tuple[float, float]] = {}

    # ---- TorchScript on CPU (the latency target that matters) ---------------
    ts_cpu = torch.jit.load(str(export_dir / "model_ts.pt"), map_location="cpu").eval()
    with torch.no_grad():
        for _ in range(WARMUP):
            ts_cpu(example)
        results["torchscript_cpu"] = timed_ms(lambda: ts_cpu(example))

    # ---- TorchScript on GPU (used when the GPU is free) ---------------------
    if torch.cuda.is_available():
        ts_gpu = torch.jit.load(str(export_dir / "model_ts.pt"), map_location="cuda").eval()
        x_gpu = example.cuda()

        def gpu_call() -> None:
            ts_gpu(x_gpu)
            torch.cuda.synchronize()  # wait for the GPU to actually finish

        with torch.no_grad():
            for _ in range(WARMUP):
                gpu_call()
            results["torchscript_gpu"] = timed_ms(gpu_call)
    else:
        print("[INFO] CUDA not available — skipping the GPU benchmark.")

    # ---- ONNX Runtime on CPU -------------------------------------------------
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(export_dir / "model.onnx"),
                                    providers=["CPUExecutionProvider"])
        feed = {"keypoints": example.numpy()}
        for _ in range(WARMUP):
            sess.run(None, feed)
        results["onnx_cpu"] = timed_ms(lambda: sess.run(None, feed))
    except ImportError:
        print("[INFO] onnxruntime not installed — skipping the ONNX benchmark.")

    print(f"\nPer-window inference latency (batch 1, seq {seq_len}, {RUNS} runs):")
    for name, (med, p95) in results.items():
        print(f"  {name:16s} median {med:7.2f} ms   p95 {p95:7.2f} ms")

    cpu_med = results["torchscript_cpu"][0]
    print(f"\nEnd-to-end budget check: classifier window {cpu_med:.1f} ms of the "
          f"{E2E_BUDGET_MS:.0f} ms budget (MediaPipe per frame + buffering uses the rest).")
    if cpu_med > E2E_BUDGET_MS * 0.5:
        print("[WARN] CPU latency uses over half the end-to-end budget — consider a")
        print("       smaller d_model/num_layers, or sequence_length 32 if raised.")
    else:
        print("[OK] Comfortably within the real-time budget on CPU.")

    with (export_dir / "benchmark.json").open("w", encoding="utf-8") as f:
        json.dump({k: {"median_ms": m, "p95_ms": p} for k, (m, p) in results.items()},
                  f, indent=2)
    print(f"Results written to {export_dir / 'benchmark.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
