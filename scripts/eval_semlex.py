"""Stage 5.3: cross-corpus evaluation on the held-out Sem-Lex sets.

    python scripts\\eval_semlex.py --run runs\\<merged> --run runs\\20260723-1455

Evaluates each run on two manifest roles:
  semlex_test    — Sem-Lex's own test split (CAVEAT: Sem-Lex is not internally
                   signer-disjoint, so after training on Sem-Lex train+val
                   these are mostly SEEN signers -> measures seen-signer
                   cross-corpus transfer)
  semlex_unseen  — our own 9-signer holdout, fully excluded from training ->
                   measures TRUE unseen-signer cross-corpus generalization

Reports top-1/top-3 per role per run. The 171-class baseline can be evaluated
too (all its classes exist in both corpora vocabularies).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.calibrate import calibrated_probs
from signbridge.config import DATA_DIR
from signbridge.data import KeypointDataset, load_manifest_items, make_loader
from signbridge.evaluation import collect_logits, topk_accuracy
from signbridge.keypoints import FEATURE_DIM
from signbridge.model import build_model

ROLES = ("semlex_test", "semlex_unseen")


def eval_run(run_dir: Path) -> dict[str, dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg, vocab, temperature = ckpt["config"], ckpt["vocab"], ckpt["temperature"]
    model = build_model(cfg, FEATURE_DIM, len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])
    out: dict[str, dict[str, float]] = {}
    for role in ROLES:
        items, _ = load_manifest_items(DATA_DIR / "merged_manifest.csv", vocab, role)
        if not items:
            print(f"  [{run_dir.name}] no extracted clips for role {role} — skipped")
            continue
        ds = KeypointDataset(items, int(cfg["data"]["sequence_length"]))
        loader = make_loader(ds, 256, shuffle=False, num_workers=0,
                             pin_memory=device.type == "cuda")
        logits, labels = collect_logits(model, loader, device)
        probs = calibrated_probs(logits, float(temperature or 1.0))
        out[role] = {
            "n": int(len(labels)),
            "top1": topk_accuracy(probs, labels, 1),
            "top3": topk_accuracy(probs, labels, 3),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    args = parser.parse_args()
    results = {}
    for run_dir in args.run:
        if not (run_dir / "best.pt").exists():
            print(f"[FAIL] no best.pt in {run_dir}")
            return 1
        results[run_dir.name] = eval_run(run_dir)

    print("\nCross-corpus results (Sem-Lex evaluation sets):")
    for name, roles in results.items():
        print(f"  {name}:")
        for role, m in roles.items():
            tag = ("seen-signer transfer" if role == "semlex_test"
                   else "TRUE unseen-signer generalization")
            print(f"    {role:14s} n={m['n']:5d}  top-1 {m['top1']:.1%}  "
                  f"top-3 {m['top3']:.1%}   ({tag})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
