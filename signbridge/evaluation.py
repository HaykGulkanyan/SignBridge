"""Test-set evaluation: accuracy metrics, confusion analysis, report files.

All numbers are computed on the OFFICIAL signer-disjoint test split only — the
model has never seen these signers, so the metrics measure honest
generalization to new people, not memorization.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .calibrate import calibrated_probs, expected_calibration_error

TOP1_TARGET = 0.72
TOP3_TARGET = 0.90


@torch.no_grad()
def collect_logits(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a loader; return (logits, labels) as numpy arrays."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for x, y, _w in loader:
        logits = model(x.to(device, non_blocking=True))
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(np.asarray(y))
    return np.concatenate(all_logits), np.concatenate(all_labels)


def topk_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Fraction of samples whose true class is among the k highest-scored."""
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([labels[i] in topk[i] for i in range(len(labels))]))


def per_class_accuracy(
    probs: np.ndarray, labels: np.ndarray, vocab: list[str]
) -> dict[str, dict[str, Any]]:
    pred = probs.argmax(axis=1)
    out: dict[str, dict[str, Any]] = {}
    for c, gloss in enumerate(vocab):
        mask = labels == c
        n = int(mask.sum())
        out[gloss] = {
            "samples": n,
            "top1": float((pred[mask] == c).mean()) if n else None,
        }
    return out


def confusion_matrix(probs: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    pred = probs.argmax(axis=1)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (labels, pred), 1)
    return cm


def most_confused_pairs(
    cm: np.ndarray, vocab: list[str], top_n: int = 30
) -> list[dict[str, Any]]:
    """The `top_n` unordered gloss pairs most often mistaken for each other.

    Consumed by the LLM module: knowing that e.g. NAME and EMAIL get confused
    lets GPT-4o-mini pick the contextually right one from the top-3 candidates.
    """
    pairs: list[tuple[int, int, int]] = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            count = int(cm[i, j] + cm[j, i])
            if count > 0:
                pairs.append((count, i, j))
    pairs.sort(reverse=True)
    return [
        {
            "pair": [vocab[i], vocab[j]],
            "count": count,
            "a_confused_as_b": int(cm[i, j]),
            "b_confused_as_a": int(cm[j, i]),
        }
        for count, i, j in pairs[:top_n]
    ]


def save_confusion_png(cm: np.ndarray, vocab: list[str], path: Path) -> None:
    """Row-normalized confusion matrix heatmap (rows = truth, cols = prediction)."""
    import matplotlib

    matplotlib.use("Agg")  # no display window; just write the file
    import matplotlib.pyplot as plt

    norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = max(10, len(vocab) * 0.14)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(norm, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(vocab)), vocab, rotation=90, fontsize=4)
    ax.set_yticks(range(len(vocab)), vocab, fontsize=4)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized), signer-disjoint test split")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate_and_report(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    vocab: list[str],
    temperature: float,
    run_reports_dir: Path,
    repo_reports_dir: Path,
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Full test evaluation; writes every report file and prints the verdict."""
    run_reports_dir.mkdir(parents=True, exist_ok=True)
    repo_reports_dir.mkdir(parents=True, exist_ok=True)

    logits, labels = collect_logits(model, test_loader, device)
    raw_probs = calibrated_probs(logits, 1.0)
    probs = calibrated_probs(logits, temperature)

    metrics: dict[str, Any] = {
        "split": "test (official, signer-disjoint)",
        "samples": int(len(labels)),
        "classes": len(vocab),
        "temperature": temperature,
        "top1": topk_accuracy(probs, labels, 1),
        "top3": topk_accuracy(probs, labels, 3),
        "top5": topk_accuracy(probs, labels, 5),
        "ece_before_calibration": expected_calibration_error(raw_probs, labels, ece_bins),
        "ece_after_calibration": expected_calibration_error(probs, labels, ece_bins),
        "per_class": per_class_accuracy(probs, labels, vocab),
    }

    cm = confusion_matrix(probs, labels, len(vocab))
    confusions = most_confused_pairs(cm, vocab, top_n=30)
    per_class = metrics["per_class"]
    worst = sorted(
        (
            {"gloss": g, **v}
            for g, v in per_class.items()
            if v["top1"] is not None
        ),
        key=lambda d: d["top1"],
    )[:30]

    with (run_reports_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    for target_dir in (run_reports_dir, repo_reports_dir):
        with (target_dir / "confusions.json").open("w", encoding="utf-8") as f:
            json.dump(confusions, f, indent=2)
        with (target_dir / "worst_classes.json").open("w", encoding="utf-8") as f:
            json.dump(worst, f, indent=2)
    save_confusion_png(cm, vocab, run_reports_dir / "confusion_matrix.png")

    # ---- The prominent, honest verdict --------------------------------------
    top1, top3 = metrics["top1"], metrics["top3"]
    print()
    print("=" * 66)
    print("TEST RESULTS — official signer-disjoint split, calibrated model")
    print(f"  samples: {metrics['samples']}   classes: {metrics['classes']}")
    print(f"  top-1: {top1:.1%}   (target >= {TOP1_TARGET:.0%})")
    print(f"  top-3: {top3:.1%}   (target >= {TOP3_TARGET:.0%})")
    print(f"  top-5: {metrics['top5']:.1%}")
    print(f"  ECE before calibration: {metrics['ece_before_calibration']:.4f}")
    print(f"  ECE after  calibration: {metrics['ece_after_calibration']:.4f} (T={temperature:.3f})")
    print("=" * 66)
    missed = []
    if top1 < TOP1_TARGET:
        missed.append(f"top-1 {top1:.1%} is {TOP1_TARGET - top1:.1%} below target")
    if top3 < TOP3_TARGET:
        missed.append(f"top-3 {top3:.1%} is {TOP3_TARGET - top3:.1%} below target")
    if missed:
        print("TARGETS MISSED — do not lower the bar; try, in order:")
        for m in missed:
            print(f"  - {m}")
        print("  1. Train longer (raise max_epochs / patience in config/train.yaml).")
        print("  2. Strengthen augmentation (rotate_deg 15, landmark_dropout 0.08).")
        print("  3. Try sequence_length 48 (more temporal detail costs little).")
        print("  4. Prune the worst classes (reports/worst_classes.json) or record")
        print("     personal samples for them (tools/record_sign.py + finetune.py).")
        print("  5. Raise the emission confidence threshold to trade recall for precision.")
    else:
        print("All classifier targets met.")
    print(f"Reports: {run_reports_dir} (+ confusions/worst_classes in {repo_reports_dir})")
    return metrics
