"""Standalone test-split evaluation of a trained run (repeatable any time).

    python scripts\\evaluate.py                    # newest run
    python scripts\\evaluate.py --run runs\\20260723-1200

Recomputes every report train.py produces at the end: top-1/3/5 overall and
per-class, ECE before/after calibration, confusion matrix PNG, metrics.json,
reports/confusions.json (30 most-confused pairs, consumed by the LLM module)
and reports/worst_classes.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import REPO_ROOT, REPORTS_DIR, RUNS_DIR
from signbridge.data import KeypointDataset, load_split_items, make_loader, resolve_keypoints_dir
from signbridge.evaluation import evaluate_and_report
from signbridge.keypoints import FEATURE_DIM
from signbridge.model import build_model


def newest_run() -> Path | None:
    runs = [r for r in sorted(RUNS_DIR.glob("*")) if (r / "best.pt").exists()]
    return runs[-1] if runs else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=None, help="run directory")
    args = parser.parse_args()

    run_dir = args.run or newest_run()
    if run_dir is None or not (run_dir / "best.pt").exists():
        print("[FAIL] No trained run with best.pt found — run train.py first.")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg, vocab = ckpt["config"], ckpt["vocab"]
    temperature = ckpt.get("temperature")
    if temperature is None:
        print("[FAIL] Checkpoint has no fitted temperature — finish train.py first")
        print("       (calibration runs automatically at the end of training).")
        return 1

    model = build_model(cfg, FEATURE_DIM, len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])

    kp_dir = resolve_keypoints_dir(cfg["data"]["keypoints_dir"])
    items, _ = load_split_items(kp_dir, vocab, "test")
    test_ds = KeypointDataset(items, int(cfg["data"]["sequence_length"]))
    test_loader = make_loader(test_ds, 128, shuffle=False,
                              num_workers=int(cfg["data"]["num_workers"]),
                              pin_memory=device.type == "cuda")

    evaluate_and_report(
        model, test_loader, device, vocab, float(temperature),
        run_reports_dir=run_dir / "reports", repo_reports_dir=REPORTS_DIR,
        ece_bins=int(cfg["calibration"]["ece_bins"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
