"""Phonological feature encoding for multi-task training (Stage 6).

Every ASL sign can be described by its parts — handshape, where it is made on
the body, whether it repeats, and so on. Sem-Lex annotates 17 such features
per sign. Training the model to predict these ALONGSIDE the gloss ("this is
FOOD, and the handshape is flat-O, and it is made at the chin") forces the
shared encoder to represent *why* signs differ instead of memorizing whole
clips. Those parts recur across thousands of signs, so a rare gloss can be
recognized partly from parts seen often elsewhere.

Only well-covered features are used: four Sem-Lex columns are annotated on
under half the training pool (Spread, Spread Change, Second Minor Location,
Nondominant Handshape) and are excluded. ASL Citizen clips have no annotations
at all — no ASL-LEX identifier links the corpora — so they carry the MISSING
label everywhere and contribute only to the gloss loss (masked loss).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# Features kept for auxiliary supervision (>=65% coverage of the merged
# training pool; measured 2026-07-30).
PHONO_FEATURES: tuple[str, ...] = (
    "Handshape", "Selected Fingers", "Flexion", "Flexion Change",
    "Thumb Position", "Thumb Contact", "Sign Type", "Path Movement",
    "Repeated Movement", "Major Location", "Minor Location", "Contact",
    "Wrist Twist",
)

# Target value meaning "no annotation" — ignored by the loss (torch's
# CrossEntropyLoss(ignore_index=-1) skips these positions entirely).
MISSING = -1


def _clean(value: Any) -> str | None:
    """Normalize one raw cell to a category string, or None when absent."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none"}:
        return None
    # Binary features arrive as floats ("1.0"/"0.0"); collapse to "0"/"1" so
    # the category set stays tiny and stable.
    try:
        f = float(text)
    except ValueError:
        return text.lower()
    return str(int(f)) if f.is_integer() else text.lower()


def build_feature_vocab(manifest: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Map each feature's observed categories to contiguous integer ids.

    Built from the TRAINING rows only — evaluation never defines categories.
    """
    train = manifest[manifest["role"] == "train"]
    vocab: dict[str, dict[str, int]] = {}
    for feature in PHONO_FEATURES:
        if feature not in train.columns:
            continue
        cats = sorted({c for c in (_clean(v) for v in train[feature]) if c is not None})
        if len(cats) >= 2:  # a single-category feature teaches nothing
            vocab[feature] = {c: i for i, c in enumerate(cats)}
    return vocab


def encode_row(row: Any, vocab: dict[str, dict[str, int]]) -> list[int]:
    """One manifest row -> per-feature integer targets (MISSING where absent)."""
    out: list[int] = []
    for feature in vocab:
        value = _clean(getattr(row, _attr(feature), None))
        mapping = vocab[feature]
        out.append(mapping.get(value, MISSING) if value is not None else MISSING)
    return out


def _attr(feature: str) -> str:
    """pandas itertuples renames 'Selected Fingers' -> '_5'-style attributes;
    callers pass dict-like rows instead, so this simply normalizes spaces."""
    return feature.replace(" ", "_")


def encode_manifest(
    manifest: pd.DataFrame, vocab: dict[str, dict[str, int]]
) -> pd.DataFrame:
    """Add one integer column per feature (named '<feature>_id')."""
    out = manifest.copy()
    for feature, mapping in vocab.items():
        out[f"{feature}_id"] = [
            mapping.get(c, MISSING) if c is not None else MISSING
            for c in (_clean(v) for v in manifest[feature])
        ]
    return out


def coverage_report(
    manifest: pd.DataFrame, vocab: dict[str, dict[str, int]]
) -> dict[str, dict[str, Any]]:
    """Per-feature: number of categories and annotated share of training rows."""
    train = manifest[manifest["role"] == "train"]
    report: dict[str, dict[str, Any]] = {}
    for feature, mapping in vocab.items():
        annotated = sum(1 for v in train[feature] if _clean(v) in mapping)
        report[feature] = {
            "categories": len(mapping),
            "annotated": annotated,
            "coverage": annotated / max(len(train), 1),
        }
    return report
