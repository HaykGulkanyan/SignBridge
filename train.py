"""Train the isolated sign classifier on the extracted keypoints.

    python train.py
    python train.py --resume runs\\20260723-1200      # continue an interrupted run

Everything configurable lives in config/train.yaml. Each run writes to its own
timestamped runs/YYYYMMDD-HHMM/ directory (never overwriting a previous run):
checkpoints (best.pt / last.pt), TensorBoard logs, a reproducibility snapshot,
calibration results, and the final signer-disjoint test report.

View the training curves live with:
    tensorboard --logdir runs
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from signbridge.calibrate import calibrated_probs, expected_calibration_error, fit_temperature
from signbridge.config import REPO_ROOT, REPORTS_DIR, RUNS_DIR, load_train_config, set_seed
from signbridge.data import (
    KeypointDataset,
    balancing_plan,
    class_counts,
    load_manifest_items,
    load_split_items,
    load_training_vocab,
    make_balanced_sampler,
    make_loader,
    resolve_keypoints_dir,
)
from signbridge.evaluation import collect_logits, evaluate_and_report, topk_accuracy
from signbridge.keypoints import FEATURE_DIM
from signbridge.model import MultiTaskSignModel, build_model, representation_dim

MIN_BATCH_SIZE = 4


def make_run_dir(resume: Path | None) -> Path:
    """New timestamped run directory, or the resumed one. Never overwrites."""
    if resume is not None:
        if not (resume / "last.pt").exists():
            print(f"[FAIL] {resume} has no last.pt to resume from.")
            sys.exit(1)
        return resume
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir = RUNS_DIR / stamp
    suffix = 1
    while run_dir.exists():  # same-minute second run: add a suffix, don't overwrite
        suffix += 1
        run_dir = RUNS_DIR / f"{stamp}-{suffix}"
    run_dir.mkdir(parents=True)
    return run_dir


def write_snapshot(
    run_dir: Path, cfg: dict[str, Any], kp_dir: Path, device: torch.device,
    split_frames: dict[str, Any],
) -> None:
    """Reproducibility snapshot: exactly what produced this run."""
    snap = run_dir / "snapshot"
    snap.mkdir(exist_ok=True)
    with (snap / "train_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
    ).stdout
    (snap / "requirements_freeze.txt").write_text(freeze, encoding="utf-8")
    with (kp_dir / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    env = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "device": str(device),
        "keypoints_dir": str(kp_dir),
        "keypoint_manifest_hash": manifest.get("config_hash"),
    }
    with (snap / "environment.json").open("w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    # Persist the resolved file list of each split actually used for this run.
    for split, df in split_frames.items():
        df.to_csv(snap / f"files_{split}.csv", index=False)


def lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    """Warmup + cosine decay, computed directly (robust to resume/batch changes).

    LR climbs linearly for `warmup_steps` (a cold start with a big LR can blow
    up training), then follows a half-cosine down to ~0.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    span = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / span)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_validation(
    model: nn.Module, loader, device: torch.device
) -> tuple[float, float, float]:
    """Return (loss, top1, top3) on a loader."""
    ce = nn.CrossEntropyLoss()
    logits, labels = collect_logits(model, loader, device)
    loss = float(ce(torch.from_numpy(logits), torch.from_numpy(labels).long()))
    probs = calibrated_probs(logits, 1.0)
    return loss, topk_accuracy(probs, labels, 1), topk_accuracy(probs, labels, 3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="alternate train.yaml")
    parser.add_argument("--resume", type=Path, default=None, help="run dir to resume")
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    set_seed(int(cfg["seed"]))

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device: cuda ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("[WARN] CUDA not available — training on CPU will be very slow.")
        print("       Run scripts\\check_gpu.py to diagnose.")

    # ---- Data ----------------------------------------------------------------
    vocab = load_training_vocab(REPO_ROOT / cfg["data"]["vocab_resolved"])
    manifest = cfg["data"].get("manifest")  # Phase 2: merged-corpora manifest
    seq_len = int(cfg["data"]["sequence_length"])
    # Stage 6: multi-task phonological auxiliary supervision (off by default).
    multitask = bool(cfg["model"].get("multitask", False))
    feature_vocab: dict[str, dict[str, int]] = {}
    phono: dict[str, Any] = {}

    items, frames = {}, {}
    if manifest:
        kp_dir = resolve_keypoints_dir(cfg["data"]["keypoints_dir"])  # hash check
        print(f"Manifest: {manifest} | training vocabulary: {len(vocab)} classes")
        if multitask:
            import pandas as pd

            from signbridge.data import load_manifest_items_multitask
            from signbridge.phono import build_feature_vocab, coverage_report

            full = pd.read_csv(REPO_ROOT / manifest, low_memory=False)
            feature_vocab = build_feature_vocab(full)
            cov = coverage_report(full, feature_vocab)
            print(f"Multi-task ON: {len(feature_vocab)} auxiliary feature heads "
                  f"(aux_weight={cfg['model'].get('aux_loss_weight', 0.2)})")
            for f, c in cov.items():
                print(f"    {f:20s} {c['categories']:3d} categories, "
                      f"{c['coverage']:.0%} of training clips annotated")
            for split in ("train", "val", "test"):
                items[split], phono[split], frames[split] = load_manifest_items_multitask(
                    REPO_ROOT / manifest, vocab, split, feature_vocab)
                print(f"  {split:5s}: {len(items[split])} clips "
                      f"{frames[split]['corpus'].value_counts().to_dict()}")
        else:
            for split in ("train", "val", "test"):
                items[split], frames[split] = load_manifest_items(
                    REPO_ROOT / manifest, vocab, split)
                by_corpus = frames[split]["corpus"].value_counts().to_dict()
                print(f"  {split:5s}: {len(items[split])} clips {by_corpus}")
    else:
        kp_dir = resolve_keypoints_dir(cfg["data"]["keypoints_dir"])
        print(f"Keypoints: {kp_dir} | training vocabulary: {len(vocab)} classes")
        for split in ("train", "val", "test"):
            items[split], frames[split] = load_split_items(kp_dir, vocab, split)
            print(f"  {split:5s}: {len(items[split])} clips")
    if not items["train"] or not items["val"]:
        print("[FAIL] Empty train or val split — check extraction output.")
        return 1

    counts = class_counts(items["train"], len(vocab))
    need_balance, class_weights = balancing_plan(
        counts, float(cfg["train"]["balance_threshold"])
    )
    balance_mode = str(cfg["train"]["balance_mode"])

    if multitask:
        from signbridge.data import MultiTaskKeypointDataset

        train_ds = MultiTaskKeypointDataset(
            items["train"], seq_len, cfg["augment"], train=True,
            seed=int(cfg["seed"]), phono=phono["train"])
    else:
        train_ds = KeypointDataset(items["train"], seq_len, cfg["augment"],
                                   train=True, seed=int(cfg["seed"]))
    # Validation/test stay single-task: they measure gloss accuracy only.
    val_ds = KeypointDataset(items["val"], seq_len)
    test_ds = KeypointDataset(items["test"], seq_len)

    # ---- Run directory + snapshot -------------------------------------------
    run_dir = make_run_dir(args.resume)
    print(f"Run directory: {run_dir}")
    write_snapshot(run_dir, cfg, kp_dir, device, frames)
    if need_balance:
        print(f"Class balancing ON (mode={balance_mode}): rarest class "
              f"{int(counts[counts > 0].min())} < 40% of median "
              f"{float(np.median(counts[counts > 0])):.0f} samples")
        with (run_dir / "balance_weights.json").open("w", encoding="utf-8") as f:
            json.dump({g: float(class_weights[i]) for i, g in enumerate(vocab)},
                      f, indent=2)
        print(f"  applied weights logged to {run_dir / 'balance_weights.json'}")

    # ---- Model / optimizer ---------------------------------------------------
    base_model = build_model(cfg, FEATURE_DIM, len(vocab))
    if multitask:
        # Auxiliary heads are training-only scaffolding: only base_model is
        # checkpointed/exported, so all downstream code sees a normal model.
        model = MultiTaskSignModel(
            base_model,
            {f: len(v) for f, v in feature_vocab.items()},
            representation_dim(cfg),
        ).to(device)
    else:
        model = base_model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    label_smoothing = float(cfg["train"]["label_smoothing"])
    loss_class_weights = (
        torch.tensor(class_weights, dtype=torch.float32, device=device)
        if (need_balance and balance_mode == "loss") else None
    )
    # reduction="none": we apply per-sample weights (used by finetune.py's
    # up-weighted personal recordings; weight is 1.0 for all dataset clips).
    criterion = nn.CrossEntropyLoss(
        label_smoothing=label_smoothing, weight=loss_class_weights, reduction="none"
    )
    # Auxiliary loss: ignore_index=-1 is what makes the loss "masked" — clips
    # without phonological annotations are skipped for that feature entirely.
    aux_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    aux_weight = float(cfg["model"].get("aux_loss_weight", 0.2))

    batch_size = int(cfg["train"]["batch_size"])
    max_epochs = int(cfg["train"]["max_epochs"])
    patience = int(cfg["train"]["early_stopping_patience"])
    grad_clip = float(cfg["train"]["grad_clip_norm"])
    base_lr = float(cfg["train"]["lr"])
    warmup_epochs = int(cfg["train"]["warmup_epochs"])

    # Only the BASE model is ever checkpointed: auxiliary heads are training
    # scaffolding, so best.pt is structurally identical to a single-task
    # checkpoint and every downstream consumer works unchanged.
    ckpt_module = model.base if multitask else model

    start_epoch = 0
    best_val_top1 = 0.0
    epochs_since_best = 0
    global_step = 0
    if args.resume is not None:
        ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        ckpt_module.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_top1 = ckpt["best_val_top1"]
        epochs_since_best = ckpt["epochs_since_best"]
        global_step = ckpt["global_step"]
        batch_size = ckpt.get("batch_size", batch_size)
        print(f"Resumed at epoch {start_epoch} (best val top-1 {best_val_top1:.1%})")

    def build_train_loader(bs: int):
        sampler = (
            make_balanced_sampler(items["train"], class_weights, int(cfg["seed"]))
            if (need_balance and balance_mode == "sampler") else None
        )
        return make_loader(
            train_ds, bs, shuffle=True, num_workers=int(cfg["data"]["num_workers"]),
            pin_memory=bool(cfg["data"]["pin_memory"]), sampler=sampler,
            seed=int(cfg["seed"]),
        )

    train_loader = build_train_loader(batch_size)
    eval_bs = max(batch_size, 64)
    val_loader = make_loader(val_ds, eval_bs, shuffle=False,
                             num_workers=int(cfg["data"]["num_workers"]),
                             pin_memory=bool(cfg["data"]["pin_memory"]))
    test_loader = make_loader(test_ds, eval_bs, shuffle=False,
                              num_workers=int(cfg["data"]["num_workers"]),
                              pin_memory=bool(cfg["data"]["pin_memory"]))

    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    def run_train_epoch() -> tuple[float, float, float]:
        nonlocal global_step
        model.train()
        total_steps = max_epochs * max(1, len(train_loader))
        warmup_steps = warmup_epochs * max(1, len(train_loader))
        loss_sum = 0.0
        aux_sum = 0.0
        correct1 = 0
        correct3 = 0
        seen = 0
        for batch in train_loader:
            if multitask:
                x, y, w, phono_targets = batch
                phono_targets = phono_targets.to(device, non_blocking=True)
            else:
                x, y, w = batch
                phono_targets = None
            lr = lr_at(global_step, total_steps, warmup_steps, base_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).long()
            w = w.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            # Mixed precision: fp16 math where safe => ~2x faster, half the VRAM.
            with torch.amp.autocast("cuda", enabled=use_amp):
                if multitask:
                    logits, aux_logits = model.forward_multitask(x)
                else:
                    logits = model(x)
                loss = (criterion(logits, y) * w).sum() / w.sum()
                if multitask:
                    # Masked auxiliary loss: ignore_index=-1 skips clips with no
                    # annotation (all ASL Citizen clips), so they contribute to
                    # the gloss objective only.
                    aux_loss = torch.zeros((), device=device)
                    for i, name in enumerate(aux_logits):
                        aux_loss = aux_loss + aux_criterion(
                            aux_logits[name], phono_targets[:, i])
                    aux_loss = aux_loss / max(len(aux_logits), 1)
                    aux_sum += float(aux_loss) * y.shape[0]
                    loss = loss + aux_weight * aux_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            bs = y.shape[0]
            loss_sum += float(loss) * bs
            top3 = logits.detach().topk(3, dim=1).indices
            correct1 += int((top3[:, 0] == y).sum())
            correct3 += int((top3 == y[:, None]).any(dim=1).sum())
            seen += bs
            writer.add_scalar("lr", lr, global_step)
        if multitask and seen:
            writer.add_scalar("train/aux_loss", aux_sum / seen, global_step)
        return loss_sum / seen, correct1 / seen, correct3 / seen

    # ---- Training loop with automatic OOM batch halving ---------------------
    print(f"\nTraining: batch_size={batch_size}, max_epochs={max_epochs}, "
          f"AMP={'on' if use_amp else 'off'}")
    first_epoch_time: float | None = None
    for epoch in range(start_epoch, max_epochs):
        t0 = time.monotonic()
        while True:
            try:
                train_loss, train_top1, train_top3 = run_train_epoch()
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size <= MIN_BATCH_SIZE:
                    print("[FAIL] Out of GPU memory even at the minimum batch size.")
                    raise
                batch_size //= 2
                print(f"[WARN] GPU out of memory — halving batch size to {batch_size} "
                      "and retrying this epoch.")
                train_loader = build_train_loader(batch_size)

        val_loss, val_top1, val_top3 = run_validation(model, val_loader, device)
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("train/top1", train_top1, epoch)
        writer.add_scalar("train/top3", train_top3, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/top1", val_top1, epoch)
        writer.add_scalar("val/top3", val_top3, epoch)

        dt = time.monotonic() - t0
        if first_epoch_time is None:
            first_epoch_time = dt
            eta_min = dt * (max_epochs - epoch - 1) / 60
            print(f"Estimated epoch time: {dt:.0f}s — worst-case total ETA "
                  f"{eta_min:.0f} min for {max_epochs - epoch - 1} more epochs "
                  "(early stopping usually finishes much sooner).")

        improved = val_top1 > best_val_top1
        if improved:
            best_val_top1 = val_top1
            epochs_since_best = 0
        else:
            epochs_since_best += 1

        state = {
            "model": ckpt_module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_top1": best_val_top1,
            "epochs_since_best": epochs_since_best,
            "batch_size": batch_size,
            "vocab": vocab,
            "config": cfg,
            "temperature": None,
        }
        torch.save(state, run_dir / "last.pt")
        if improved:
            torch.save(state, run_dir / "best.pt")

        marker = " *best*" if improved else ""
        print(f"epoch {epoch + 1:3d}/{max_epochs}  "
              f"train loss {train_loss:.3f} top1 {train_top1:.1%}  |  "
              f"val loss {val_loss:.3f} top1 {val_top1:.1%} top3 {val_top3:.1%}  "
              f"({dt:.0f}s){marker}")

        if epochs_since_best >= patience:
            print(f"Early stopping: no val top-1 improvement in {patience} epochs.")
            break

    writer.close()

    # ---- Calibration on the validation set ----------------------------------
    print("\nFitting temperature scaling on the validation set ...")
    best = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    ckpt_module.load_state_dict(best["model"])
    val_logits, val_labels = collect_logits(model, val_loader, device)
    temperature = fit_temperature(torch.from_numpy(val_logits),
                                  torch.from_numpy(val_labels))
    ece_bins = int(cfg["calibration"]["ece_bins"])
    ece_before = expected_calibration_error(
        calibrated_probs(val_logits, 1.0), val_labels, ece_bins)
    ece_after = expected_calibration_error(
        calibrated_probs(val_logits, temperature), val_labels, ece_bins)
    print(f"  T = {temperature:.3f} | val ECE {ece_before:.4f} -> {ece_after:.4f}")
    best["temperature"] = temperature
    torch.save(best, run_dir / "best.pt")
    with (run_dir / "calibration.json").open("w", encoding="utf-8") as f:
        json.dump({"temperature": temperature,
                   "val_ece_before": ece_before, "val_ece_after": ece_after}, f, indent=2)

    # ---- Final signer-disjoint test evaluation ------------------------------
    evaluate_and_report(
        model, test_loader, device, vocab, temperature,
        run_reports_dir=run_dir / "reports", repo_reports_dir=REPORTS_DIR,
        ece_bins=ece_bins,
    )
    print(f"\nNext: python scripts\\export_model.py --run {run_dir}")
    return 0


if __name__ == "__main__":
    # Required on Windows: DataLoader workers spawn new processes that re-import
    # this file; without the guard they would each re-run training.
    sys.exit(main())
