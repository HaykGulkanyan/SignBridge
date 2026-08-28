"""Export the best checkpoint (with its fitted temperature) to TorchScript + ONNX.

    python scripts\\export_model.py                    # newest run
    python scripts\\export_model.py --run runs\\20260723-1200

The exported graph outputs CALIBRATED PROBABILITIES (softmax(logits / T) with
the temperature baked in), so every consumer — realtime inference, benchmark,
future web layer — gets trustworthy confidences without extra steps.

Outputs in <run>/export/: model_ts.pt (TorchScript), model.onnx, export.json
(vocab, temperature, sequence_length, feature layout).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.keypoints import FEATURE_DIM
from signbridge.model import build_model
from scripts.evaluate import newest_run  # same run-discovery logic


class CalibratedModel(nn.Module):
    """Classifier + baked-in temperature: input keypoints, output probabilities."""

    def __init__(self, model: nn.Module, temperature: float) -> None:
        super().__init__()
        self.model = model
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x) / self.temperature, dim=-1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=None, help="run directory")
    args = parser.parse_args()

    run_dir = args.run or newest_run()
    if run_dir is None or not (run_dir / "best.pt").exists():
        print("[FAIL] No trained run with best.pt found — run train.py first.")
        return 1

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg, vocab = ckpt["config"], ckpt["vocab"]
    temperature = ckpt.get("temperature")
    if temperature is None:
        print("[FAIL] No fitted temperature in best.pt — finish train.py first.")
        return 1

    model = build_model(cfg, FEATURE_DIM, len(vocab))
    model.load_state_dict(ckpt["model"])
    model.eval()
    wrapped = CalibratedModel(model, float(temperature)).eval()

    seq_len = int(cfg["data"]["sequence_length"])
    example = torch.zeros(1, seq_len, FEATURE_DIM)
    out_dir = run_dir / "export"
    out_dir.mkdir(exist_ok=True)

    # TorchScript: a self-contained, Python-free snapshot of the model graph.
    # check_trace=False: nn.TransformerEncoder chooses different (equivalent)
    # internal fast-path branches between invocations, which trips the graph
    # comparison with a spurious TracingCheckError. Real correctness is
    # verified below by comparing OUTPUTS on multiple inputs instead.
    ts = torch.jit.trace(wrapped, example, check_trace=False)
    ts_path = out_dir / "model_ts.pt"
    ts.save(str(ts_path))
    print(f"[OK] TorchScript -> {ts_path}")

    # ONNX: an open interchange format runnable by onnxruntime and others.
    onnx_path = out_dir / "model.onnx"
    torch.onnx.export(
        wrapped, example, str(onnx_path),
        input_names=["keypoints"], output_names=["probs"],
        dynamic_axes={"keypoints": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
    )
    print(f"[OK] ONNX        -> {onnx_path}")

    # Sanity check: the two exports must agree with the original model, on the
    # zero example AND on random data (a stronger test than the graph diff).
    rand = torch.randn(2, seq_len, FEATURE_DIM)
    with torch.no_grad():
        ref, ref_rand = wrapped(example), wrapped(rand)
        ts_out, ts_rand = ts(example), ts(rand)
    if not (torch.allclose(ref, ts_out, atol=1e-5)
            and torch.allclose(ref_rand, ts_rand, atol=1e-5)):
        print("[FAIL] TorchScript output diverges from the original model.")
        return 1
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {"keypoints": example.numpy()})[0]
        if not torch.allclose(ref, torch.from_numpy(onnx_out), atol=1e-4):
            print("[FAIL] ONNX output diverges from the original model.")
            return 1
        print("[OK] TorchScript and ONNX outputs match the original model.")
    except ImportError:
        print("[WARN] onnxruntime not installed — skipped the ONNX parity check.")

    with (out_dir / "export.json").open("w", encoding="utf-8") as f:
        json.dump({
            "vocab": vocab,
            "temperature": float(temperature),
            "sequence_length": seq_len,
            "feature_dim": FEATURE_DIM,
            "output": "calibrated probabilities (temperature baked in)",
            "arch": cfg["model"]["arch"],
        }, f, indent=2)
    print(f"[OK] Metadata    -> {out_dir / 'export.json'}")
    print(f"\nNext: python scripts\\benchmark.py --run {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
