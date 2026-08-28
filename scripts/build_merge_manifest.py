"""Stage 2: build data/merged_manifest.csv + regenerate vocab files.

    python scripts\\build_merge_manifest.py

Outputs:
  data/vocab_resolved.json      — REGENERATED for the 171-class vocabulary
                                  (from runs/20260723-1455's snapshot; the file
                                  previously held the abandoned 250-trim)
  data/vocab_resolved_250.json  — the 250-class superset (preserved copy)
  data/merged_manifest.csv      — one row per selected clip (both corpora,
                                  namespaced signers, roles, phono features)
  reports/merge_report.md       — counts, imbalance, balancing weights
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import DATA_DIR, REPORTS_DIR
from signbridge.data import balancing_plan
from signbridge.merge import build_manifest

SNAP = Path(r"c:\Files\SignBridge\runs\20260723-1455\snapshot")
SEMLEX_ROOT = Path(r"C:\Files\SignBridge\Sem_Lex")
ASLC_KP = "keypoints-ba2f62e9"
BALANCE_THRESHOLD = 0.4


def regenerate_vocabs() -> tuple[list[str], list[str]]:
    """171-class vocab from the run snapshot; preserve the 250 file."""
    cur = DATA_DIR / "vocab_resolved.json"
    dest_250 = DATA_DIR / "vocab_resolved_250.json"
    with cur.open("r", encoding="utf-8") as f:
        existing = json.load(f)
    if existing["training_vocab_size"] == 250 and not dest_250.exists():
        shutil.copy(cur, dest_250)
        print(f"preserved 250-class vocab -> {dest_250}")
    with dest_250.open("r", encoding="utf-8") as f:
        vocab_250 = json.load(f)["training_vocab"]

    frames = [pd.read_csv(SNAP / f"files_{s}.csv", dtype=str) for s in ("train", "val", "test")]
    files = pd.concat(frames, ignore_index=True)
    vocab_171 = sorted(files["target"].unique())
    variant_map = {
        t: sorted(files[files["target"] == t]["dataset_gloss"].unique())
        for t in vocab_171
    }
    with cur.open("w", encoding="utf-8") as f:
        json.dump({
            "generated": datetime.now().isoformat(timespec="seconds"),
            "source": "runs/20260723-1455/snapshot (Phase-2 regeneration)",
            "training_vocab_size": len(vocab_171),
            "training_vocab": vocab_171,
            "variant_map": variant_map,
        }, f, indent=2)
    print(f"regenerated {cur} with the {len(vocab_171)}-class vocabulary")
    assert set(vocab_171) <= set(vocab_250), "250 vocab must be a superset of 171"
    return vocab_171, vocab_250


def main() -> int:
    vocab_171, vocab_250 = regenerate_vocabs()
    meta = pd.read_csv(SEMLEX_ROOT / "semlex_metadata.csv", low_memory=False)
    aslc_index = pd.read_csv(DATA_DIR / ASLC_KP / "index.csv", dtype=str,
                             keep_default_na=False)

    # Manifest covers the 250-class SUPERSET (user decision: extract once,
    # train 171 first, then 250). Training filters rows by its own vocab.
    manifest, report = build_manifest(
        semlex_meta=meta, semlex_root=SEMLEX_ROOT, aslc_index=aslc_index,
        aslc_kp_dirname=ASLC_KP, vocab=vocab_250,
    )
    manifest.to_csv(DATA_DIR / "merged_manifest.csv", index=False)

    # ---- per-class counts + balancing (for the 171 TRAINING run) ------------
    lines = ["# Merge report", "", f"Generated: {datetime.now().isoformat(timespec='seconds')}", ""]
    for name, vocab in (("171", vocab_171), ("250", vocab_250)):
        train = manifest[(manifest["role"] == "train") & manifest["target"].isin(vocab)]
        counts_by_class = train.groupby("target")["npy"].count()
        counts = np.array([int(counts_by_class.get(c, 0)) for c in vocab])
        med = float(np.median(counts[counts > 0]))
        imbalance = counts[counts > 0].max() / max(counts[counts > 0].min(), 1)
        need, weights = balancing_plan(counts, BALANCE_THRESHOLD)
        n_below = int((counts < BALANCE_THRESHOLD * med).sum())
        lines += [
            f"## {name}-class training pool",
            f"- training clips: {len(train)} "
            f"(aslcitizen {int((train['corpus']=='aslcitizen').sum())}, "
            f"semlex {int((train['corpus']=='semlex').sum())})",
            f"- per-class: min {counts.min()}, median {med:.0f}, max {counts.max()}",
            f"- imbalance ratio (max/min): {imbalance:.1f}",
            f"- classes below 40% of median: {n_below} -> balancing fires: {need}",
            "",
        ]
        print(f"[{name}-class] train clips {len(train)}, per-class min {counts.min()} "
              f"median {med:.0f} max {counts.max()}, imbalance {imbalance:.1f}, "
              f"balancing: {need} ({n_below} classes below threshold)")
        if name == "171":
            lines.append("### Weights for the no-gain classes (sampler weight = median/count):")
            for g in ("CHILD", "CLOSE", "HUNDRED", "PHONE"):
                if g in vocab:
                    idx = vocab.index(g)
                    lines.append(f"- {g}: count {counts[idx]}, weight {weights[idx]:.2f}")
                    print(f"    {g}: count {counts[idx]}, sampler weight {weights[idx]:.2f}")
            lines.append("")
            top = sorted(zip(vocab, counts, weights), key=lambda t: -t[2])[:15]
            lines.append("### 15 largest balancing weights:")
            lines += [f"- {g}: count {c}, weight {w:.2f}" for g, c, w in top]
            lines.append("")

    lines += [
        "## Roles",
        manifest["role"].value_counts().to_string(),
        "",
        "## Sem-Lex cleaning",
        json.dumps(report["semlex_cleaning"], indent=2),
        "",
        f"## Unseen-signer holdout: signers {report['unseen_holdout_signers']} "
        f"({report['unseen_holdout_clips']} clips withheld from training)",
        "",
        f"Ambiguous Sem-Lex labels excluded pending decision: "
        f"{report['ambiguous_labels_excluded'] or 'none'}",
        f"Sem-Lex missing on disk (dropped): {report['semlex_missing_on_disk']}",
        f"Sem-Lex-test signers also present in training (seen-signer transfer "
        f"caveat): {report['semlex_test_signers_also_in_train']}",
    ]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "merge_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nmanifest: {DATA_DIR / 'merged_manifest.csv'} ({len(manifest)} rows)")
    print(f"report:   {REPORTS_DIR / 'merge_report.md'}")
    print("roles:", manifest["role"].value_counts().to_dict())
    print(f"unseen holdout: signers {report['unseen_holdout_signers']} "
          f"({report['unseen_holdout_clips']} clips)")
    if report["ambiguous_labels_excluded"]:
        print(f"[ATTN] ambiguous labels excluded pending decision: "
              f"{report['ambiguous_labels_excluded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
