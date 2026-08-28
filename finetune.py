"""Fine-tune a trained checkpoint with your personal recordings.

    python finetune.py                                   # newest run + all personal data
    python finetune.py --run runs\\20260723-1200

Two purposes (spec):
  - MISSING glosses: recordings for glosses absent from ASL Citizen are added
    as NEW output classes (the head grows; old class weights are kept).
  - personalization: extra recordings of known glosses adapt the model to YOUR
    signing. Personal samples are weighted higher in the loss
    (finetune.personal_weight in config/train.yaml).

With very few personal samples set finetune.head_only: true — only the final
classification layer trains, which cannot damage the learned motion features.

A fraction of personal samples per gloss is held out for validation; early
stopping watches combined val top-1. Output: a NEW timestamped run directory
(fine-tuning never overwrites the base run) with best.pt, refit temperature,
and instructions to re-export.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from signbridge.calibrate import calibrated_probs, expected_calibration_error, fit_temperature
from signbridge.config import DATA_DIR, REPO_ROOT, set_seed
from signbridge.data import (
    ClipItem,
    KeypointDataset,
    load_manifest_items,
    load_split_items,
    make_loader,
    resolve_keypoints_dir,
)
from signbridge.evaluation import collect_logits, topk_accuracy
from signbridge.keypoints import FEATURE_DIM
from signbridge.model import SignBiLSTM, SignTransformer, build_model
from train import make_run_dir, run_validation

PERSONAL_DIR = DATA_DIR / "personal"


def load_personal_items(vocab: list[str], val_fraction: float, weight: float,
                        seed: int) -> tuple[list[str], list[ClipItem], list[ClipItem]]:
    """Personal recordings -> (extended vocab, train items, val items)."""
    index_path = PERSONAL_DIR / "index.csv"
    if not index_path.exists():
        print(f"[FAIL] {index_path} not found — record samples first:")
        print("       python tools\\record_sign.py --gloss <NAME>")
        sys.exit(1)
    index = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    new_glosses = sorted(set(index["target"]) - set(vocab))
    extended = list(vocab) + new_glosses  # old class ids keep their positions
    label_of = {g: i for i, g in enumerate(extended)}

    rng = np.random.default_rng(seed)
    by_gloss: dict[str, list[Path]] = defaultdict(list)
    for r in index.itertuples(index=False):
        by_gloss[r.target].append(PERSONAL_DIR / r.npy)
    train_items, val_items = [], []
    for gloss, paths in sorted(by_gloss.items()):
        paths = sorted(paths)
        rng.shuffle(paths)
        n_val = max(1, int(round(len(paths) * val_fraction))) if len(paths) > 1 else 0
        for i, p in enumerate(paths):
            item = ClipItem(npy_path=p, label=label_of[gloss], weight=weight)
            (val_items if i < n_val else train_items).append(item)
    return extended, train_items, val_items


def grow_head(model: nn.Module, old_n: int, new_n: int) -> None:
    """Extend the classification layer with rows for the new glosses.

    Existing class weights are copied so nothing already learned is lost; new
    rows start randomly initialized and learn from the personal samples.
    """
    if new_n == old_n:
        return
    if isinstance(model, (SignTransformer, SignBiLSTM)):
        old_head = model.head
        new_head = nn.Linear(old_head.in_features, new_n)
        with torch.no_grad():
            new_head.weight[:old_n] = old_head.weight
            new_head.bias[:old_n] = old_head.bias
        model.head = new_head
    else:
        raise TypeError(f"Cannot grow head of {type(model).__name__}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=None, help="base run directory")
    args = parser.parse_args()

    from scripts.evaluate import newest_run

    base_run = args.run or newest_run()
    if base_run is None or not (base_run / "best.pt").exists():
        print("[FAIL] No trained run found — run train.py first.")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(base_run / "best.pt", map_location=device, weights_only=False)
    cfg, vocab = ckpt["config"], ckpt["vocab"]
    ft = cfg["finetune"]
    set_seed(int(cfg["seed"]))

    extended_vocab, personal_train, personal_val = load_personal_items(
        vocab, float(ft["personal_val_fraction"]), float(ft["personal_weight"]),
        int(cfg["seed"]),
    )
    new_glosses = extended_vocab[len(vocab):]
    print(f"Personal data: {len(personal_train)} train / {len(personal_val)} val samples"
          f" | new glosses added to the vocabulary: {new_glosses or 'none'}")

    model = build_model(cfg, FEATURE_DIM, len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])
    grow_head(model, len(vocab), len(extended_vocab))
    model = model.to(device)

    head_only = bool(ft["head_only"])
    if head_only:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("head.")
        print("head_only: training ONLY the final classification layer.")

    # Mix personal samples with the base model's OWN training clips so the
    # model keeps its general skill while adapting (guards against
    # catastrophic forgetting). Manifest-trained (merged-corpora) base models
    # replay the merged pool; older models replay ASL Citizen via index.csv.
    seq_len = int(cfg["data"]["sequence_length"])
    manifest = cfg["data"].get("manifest")
    if manifest:
        base_train, _ = load_manifest_items(REPO_ROOT / manifest, vocab, "train")
        base_val, _ = load_manifest_items(REPO_ROOT / manifest, vocab, "val")
    else:
        kp_dir = resolve_keypoints_dir(cfg["data"]["keypoints_dir"])
        base_train, _ = load_split_items(kp_dir, vocab, "train")
        base_val, _ = load_split_items(kp_dir, vocab, "val")
    train_items = base_train + personal_train
    val_items = base_val + personal_val

    train_ds = KeypointDataset(train_items, seq_len, cfg["augment"], train=True,
                               seed=int(cfg["seed"]))
    val_ds = KeypointDataset(val_items, seq_len)
    nw = int(cfg["data"]["num_workers"])
    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, int(cfg["train"]["batch_size"]),
                               shuffle=True, num_workers=nw, pin_memory=pin,
                               seed=int(cfg["seed"]))
    val_loader = make_loader(val_ds, 128, shuffle=False, num_workers=nw, pin_memory=pin)

    run_dir = make_run_dir(None)
    print(f"Fine-tune run directory: {run_dir}")
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(ft["lr"]), weight_decay=float(cfg["train"]["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(cfg["train"]["label_smoothing"]), reduction="none"
    )
    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_top1 = 0.0
    epochs = int(ft["epochs"])
    for epoch in range(epochs):
        t0 = time.monotonic()
        model.train()
        loss_sum, seen = 0.0, 0
        for x, y, w in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).long()
            w = w.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = (criterion(model(x), y) * w).sum() / w.sum()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss) * y.shape[0]
            seen += y.shape[0]
        val_loss, val_top1, val_top3 = run_validation(model, val_loader, device)
        improved = val_top1 > best_top1
        if improved:
            best_top1 = val_top1
            torch.save({"model": model.state_dict(), "vocab": extended_vocab,
                        "config": cfg, "temperature": None,
                        "finetuned_from": str(base_run), "epoch": epoch},
                       run_dir / "best.pt")
        print(f"epoch {epoch + 1:2d}/{epochs}  train loss {loss_sum / seen:.3f}  |  "
              f"val top1 {val_top1:.1%} top3 {val_top3:.1%}  "
              f"({time.monotonic() - t0:.0f}s){' *best*' if improved else ''}")

    # Refit the temperature: the head changed, so old calibration is stale.
    print("\nRefitting temperature on the combined validation set ...")
    best = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    logits, labels = collect_logits(model, val_loader, device)
    temperature = fit_temperature(torch.from_numpy(logits), torch.from_numpy(labels))
    bins = int(cfg["calibration"]["ece_bins"])
    print(f"  T = {temperature:.3f} | val ECE "
          f"{expected_calibration_error(calibrated_probs(logits, 1.0), labels, bins):.4f}"
          f" -> {expected_calibration_error(calibrated_probs(logits, temperature), labels, bins):.4f}")
    best["temperature"] = temperature
    torch.save(best, run_dir / "best.pt")
    probs = calibrated_probs(logits, temperature)
    print(f"  combined val top-1 {topk_accuracy(probs, labels, 1):.1%}")
    with (run_dir / "finetune.json").open("w", encoding="utf-8") as f:
        json.dump({"base_run": str(base_run), "new_glosses": new_glosses,
                   "personal_train": len(personal_train),
                   "personal_val": len(personal_val),
                   "head_only": head_only, "temperature": temperature}, f, indent=2)
    print(f"\nNext: python scripts\\export_model.py --run {run_dir}")
    print("      (realtime auto-picks the newest export)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
