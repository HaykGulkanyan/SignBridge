"""Sem-Lex merge: cleaning, matching, namespacing, and manifest construction.

Implements the Phase-2 rules (R1-R4) and the user's Stage-1 decisions:
  - label_type == "asllex" only (R1)
  - one shared normalizer (R2; underscores handled in signbridge.vocab)
  - signer namespacing `semlex_<id>` / `aslcitizen_<id>` (R3 — CRITICAL:
    the corpora number their signers independently; without namespacing,
    signer 42 of one corpus would collide with signer 42 of the other and
    silently destroy signer-disjointness)
  - Sem-Lex train+val -> our training pool; Sem-Lex test held out (R4)
  - dedupe by video_id; exclude videos with conflicting labels
  - VIDEO class: Sem-Lex 'movie' only — 'film' is NOT matched (user decision)
  - signer-disjoint holdout: N whole Sem-Lex signers removed from training
    to enable a true unseen-signer cross-corpus evaluation
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .config import config_hash
from .keypoints import EXTRACTION_PARAMS
from .vocab import normalize_gloss, strip_variant

# Sem-Lex normalized label keys that must NOT match, per explicit user decision.
SEMLEX_KEY_EXCLUDE: frozenset[str] = frozenset({"FILM"})

PHONO_COLUMNS: tuple[str, ...] = (
    "Handshape", "Selected Fingers", "Flexion", "Flexion Change", "Spread",
    "Spread Change", "Thumb Position", "Thumb Contact", "Sign Type",
    "Path Movement", "Repeated Movement", "Major Location", "Minor Location",
    "Second Minor Location", "Contact", "Nondominant Handshape", "Wrist Twist",
)

# Versioned merge parameters — hashed into the Sem-Lex keypoint directory name
# so different merge rules can never share a directory (spec 2.3).
MERGE_PARAMS: dict[str, Any] = {
    "merge_version": 1,
    "extraction": EXTRACTION_PARAMS,
    "label_type": "asllex",
    "dedupe_by_video_id": True,
    "exclude_conflicting_labels": True,
    "semlex_key_exclude": sorted(SEMLEX_KEY_EXCLUDE),
    "timestamp_sidecar": True,
}


def semlex_keypoints_dirname() -> str:
    return f"keypoints-semlex-{config_hash(MERGE_PARAMS)}"


def namespace_signer(corpus: str, raw_id: object) -> str:
    """R3: prefix every signer id with its corpus namespace."""
    if corpus == "semlex":
        return f"semlex_{raw_id}"
    if corpus == "aslcitizen":
        return f"aslcitizen_{raw_id}"
    raise ValueError(f"unknown corpus {corpus!r}")


def clean_semlex(meta: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply R1 + dedupe/conflict decisions. Returns (rows, exclusion stats)."""
    stats: dict[str, int] = {"total_rows": len(meta)}
    asl = meta[meta["label_type"] == "asllex"].copy()
    stats["non_asllex_excluded"] = len(meta) - len(asl)

    conflict_ids = (
        asl.groupby("video_id")["label"].nunique().loc[lambda s: s > 1].index
    )
    stats["conflicting_label_videos_excluded"] = len(conflict_ids)
    asl = asl[~asl["video_id"].isin(conflict_ids)]

    before = len(asl)
    asl = asl.drop_duplicates("video_id", keep="first")
    stats["duplicate_rows_dropped"] = before - len(asl)
    return asl, stats


def build_class_keys(index: pd.DataFrame, vocab: list[str]) -> dict[str, set[str]]:
    """Normalized key -> classes, from class names + their folded ASL Citizen
    glosses (variants/aliases), each also variant-stripped. FILM excluded for
    Sem-Lex matching per the VIDEO decision."""
    keys: dict[str, set[str]] = defaultdict(set)

    def add(key: str, cls: str) -> None:
        if key and key not in SEMLEX_KEY_EXCLUDE:
            keys[key].add(cls)

    for cls in vocab:
        n = normalize_gloss(cls)
        add(n, cls)
        add(strip_variant(n)[0], cls)
    sub = index[index["target"].isin(set(vocab))]
    for row in sub.drop_duplicates(["dataset_gloss", "target"]).itertuples():
        n = normalize_gloss(row.dataset_gloss)
        add(n, row.target)
        add(strip_variant(n)[0], row.target)
    return dict(keys)


def match_semlex(
    labels: pd.Series, class_keys: dict[str, set[str]]
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """label -> class for unambiguous matches; ambiguous -> reported, excluded."""
    label_to_class: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for label in labels.dropna().unique():
        n = normalize_gloss(str(label))
        hit = class_keys.get(n) or class_keys.get(strip_variant(n)[0]) or set()
        if len(hit) == 1:
            label_to_class[label] = next(iter(hit))
        elif len(hit) > 1:
            ambiguous[label] = sorted(hit)  # never auto-merge (spec 1.4)
    return label_to_class, ambiguous


def pick_unseen_holdout(
    matched: pd.DataFrame, min_clips: int = 400
) -> tuple[list[int], int]:
    """Choose the SMALLEST-contribution Sem-Lex signers whose matched train+val
    clips total >= min_clips; held out entirely for unseen-signer evaluation."""
    pool = matched[matched["split"].isin(["train", "val"])]
    contrib = pool.groupby("signer_id")["video_id"].count().sort_values()
    chosen: list[int] = []
    total = 0
    for signer, n in contrib.items():
        if total >= min_clips:
            break
        chosen.append(int(signer))
        total += int(n)
    return chosen, total


def build_manifest(
    semlex_meta: pd.DataFrame,
    semlex_root: Path,
    aslc_index: pd.DataFrame,
    aslc_kp_dirname: str,
    vocab: list[str],
    holdout_min_clips: int = 400,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble the merged manifest (spec 2.1). Returns (manifest, report)."""
    report: dict[str, Any] = {}
    cleaned, stats = clean_semlex(semlex_meta)
    report["semlex_cleaning"] = stats

    class_keys = build_class_keys(aslc_index, vocab)
    label_to_class, ambiguous = match_semlex(cleaned["label"], class_keys)
    report["ambiguous_labels_excluded"] = ambiguous

    matched = cleaned[cleaned["label"].isin(label_to_class)].copy()
    matched["target"] = matched["label"].map(label_to_class)

    # drop rows whose video file is absent on disk
    exists = matched.apply(
        lambda r: (semlex_root / r["split"] / f"{r['video_id']}.webm").exists(), axis=1
    )
    report["semlex_missing_on_disk"] = int((~exists).sum())
    matched = matched[exists]

    holdout_signers, holdout_clips = pick_unseen_holdout(matched, holdout_min_clips)
    report["unseen_holdout_signers"] = holdout_signers
    report["unseen_holdout_clips"] = holdout_clips

    def semlex_role(row: pd.Series) -> str:
        if int(row["signer_id"]) in set(holdout_signers):
            return "semlex_unseen"          # never trains, true unseen signers
        return "semlex_test" if row["split"] == "test" else "train"

    sem_rows = pd.DataFrame({
        "corpus": "semlex",
        "signer": [namespace_signer("semlex", s) for s in matched["signer_id"]],
        "source_split": matched["split"].values,
        "role": matched.apply(semlex_role, axis=1).values,
        "video_path": [
            str(Path("Sem_Lex") / s / f"{v}.webm")
            for s, v in zip(matched["split"], matched["video_id"])
        ],
        "npy": [f"{v}.npy" for v in matched["video_id"]],
        "kp_dir": semlex_keypoints_dirname(),
        "target": matched["target"].values,
        "norm_gloss": [normalize_gloss(str(x)) for x in matched["label"]],
    })
    for col in PHONO_COLUMNS:
        sem_rows[col] = matched[col].values if col in matched.columns else None

    aslc = aslc_index[aslc_index["target"].isin(set(vocab))].copy()
    aslc_rows = pd.DataFrame({
        "corpus": "aslcitizen",
        "signer": [namespace_signer("aslcitizen", p) for p in aslc["participant"]],
        "source_split": aslc["split"].values,
        "role": aslc["split"].values,  # ASL Citizen splits used as-is (R4)
        "video_path": [str(Path("ASL_Citizen") / "videos" / f) for f in aslc["video_file"]],
        "npy": aslc["npy"].values,
        "kp_dir": aslc_kp_dirname,
        "target": aslc["target"].values,
        "norm_gloss": [normalize_gloss(str(g)) for g in aslc["dataset_gloss"]],
    })
    for col in PHONO_COLUMNS:
        aslc_rows[col] = None

    manifest = pd.concat([aslc_rows, sem_rows], ignore_index=True)

    # ---- R3 invariants: fail loudly rather than produce a poisoned manifest --
    bad_ns = manifest[~manifest["signer"].str.match(r"^(semlex|aslcitizen)_")]
    if len(bad_ns):
        raise ValueError(f"unnamespaced signers present: {bad_ns['signer'].unique()[:5]}")
    train_signers = set(manifest.loc[manifest["role"] == "train", "signer"])
    for eval_role in ("test", "semlex_test", "semlex_unseen"):
        overlap = train_signers & set(manifest.loc[manifest["role"] == eval_role, "signer"])
        if eval_role in ("test", "semlex_unseen") and overlap:
            raise ValueError(f"signer leak into training from {eval_role}: {sorted(overlap)[:5]}")
    report["semlex_test_signers_also_in_train"] = len(
        train_signers & set(manifest.loc[manifest["role"] == "semlex_test", "signer"])
    )
    return manifest, report
