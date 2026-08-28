"""Demo-mode accuracy: test-split evaluation restricted to demo_vocab.yaml.

    python scripts\\demo_eval.py --run runs\\A --run runs\\B    # side-by-side

Simulates exactly what a live demo does: only test clips whose gloss is in the
demo vocabulary are considered, and the classifier's calibrated probabilities
are masked to the demo subset (renormalized) before argmax. Reports overall and
per-gloss top-1 for each run so weak demo words can be swapped out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.calibrate import calibrated_probs
from signbridge.config import CONFIG_DIR, load_inference_config
from signbridge.data import KeypointDataset, load_split_items, make_loader, resolve_keypoints_dir
from signbridge.evaluation import collect_logits
from signbridge.keypoints import FEATURE_DIM
from signbridge.model import build_model


def demo_words(vocab_path: Path | None = None) -> list[str]:
    inf = load_inference_config()
    path = vocab_path or Path(str((inf.get("demo") or {}).get("vocab", CONFIG_DIR / "demo_vocab.yaml")))
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return [str(w).strip().upper() for w in raw["demo_vocab"]]


def eval_run(run_dir: Path, words: list[str]) -> dict[str, float | dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg, vocab, temperature = ckpt["config"], ckpt["vocab"], ckpt["temperature"]
    model = build_model(cfg, FEATURE_DIM, len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])

    present = [w for w in words if w in vocab]
    missing = sorted(set(words) - set(present))
    if missing:
        print(f"  [WARN] {run_dir.name}: demo words not in model vocab: {missing}")
    keep_idx = np.array([vocab.index(w) for w in present])

    kp_dir = resolve_keypoints_dir(cfg["data"]["keypoints_dir"])
    items, _ = load_split_items(kp_dir, vocab, "test")
    demo_labels = {vocab.index(w) for w in present}
    items = [it for it in items if it.label in demo_labels]
    ds = KeypointDataset(items, int(cfg["data"]["sequence_length"]))
    loader = make_loader(ds, 128, shuffle=False, num_workers=0,
                         pin_memory=device.type == "cuda")
    logits, labels = collect_logits(model, loader, device)
    probs = calibrated_probs(logits, float(temperature))

    # Mask to demo classes and renormalize — same math as realtime demo mode.
    masked = np.zeros_like(probs)
    masked[:, keep_idx] = probs[:, keep_idx]
    pred = masked.argmax(axis=1)

    per_gloss: dict[str, float] = {}
    for w in present:
        c = vocab.index(w)
        m = labels == c
        if m.any():
            per_gloss[w] = float((pred[m] == c).mean())
    overall = float((pred == labels).mean())
    return {"overall": overall, "n": int(len(labels)), "per_gloss": per_gloss}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="run directory (repeatable for side-by-side)")
    parser.add_argument("--vocab", type=Path, default=None,
                        help="alternate demo vocab yaml (default: inference.yaml demo.vocab)")
    args = parser.parse_args()

    words = demo_words(args.vocab)
    print(f"Demo vocabulary: {len(words)} glosses\n")
    results = {}
    for run_dir in args.run:
        if not (run_dir / "best.pt").exists():
            print(f"[FAIL] no best.pt in {run_dir}")
            return 1
        results[run_dir.name] = eval_run(run_dir, words)

    names = list(results)
    header = "gloss".ljust(14) + "".join(n.rjust(16) for n in names)
    print("\n" + header)
    print("-" * len(header))
    for w in words:
        row = w.ljust(14)
        for n in names:
            v = results[n]["per_gloss"].get(w)
            row += (f"{v:.1%}" if v is not None else "-").rjust(16)
        print(row)
    print("-" * len(header))
    row = "OVERALL".ljust(14)
    for n in names:
        row += f"{results[n]['overall']:.1%}".rjust(16)
    print(row + f"   (n per run: {[results[n]['n'] for n in names]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
