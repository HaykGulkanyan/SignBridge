"""Match the target vocabulary against ASL Citizen and build the training set.

    python scripts\\filter_vocab.py

Outputs:
  data/selected_clips.csv     — every selected video: file, dataset gloss,
                                target label, split, participant
  data/vocab_resolved.json    — the TRAINING vocabulary (sorted covered targets),
                                variant/alias mappings, per-split counts
  reports/vocab_coverage.md   — human-readable coverage report
  reports/missing_glosses.md  — targets with no data; must be self-recorded via
                                tools/record_sign.py before they can be recognized

Matching rules (see signbridge/vocab.py): normalized comparison (uppercase, strip
hyphens/apostrophes/spaces), numeric variant folding (SPECIAL1+SPECIAL2 -> one
SPECIAL class), and the manual alias map in config/gloss_aliases.yaml whose
targets are validated against the real CSV glosses — never invented. Unmatched
words are listed with near-miss suggestions for manual aliasing.

Missing glosses do NOT fail the pipeline: we train on the covered subset and
record the actual covered count.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import CONFIG_DIR, DATA_DIR, DATASET_DIR, REPORTS_DIR
from signbridge.vocab import load_aliases, load_vocab, match_vocab, suggest_near_misses

SPLITS = ("train", "val", "test")

# Curated synonym CANDIDATES for known-missing vocab words: dataset glosses that
# plausibly denote the same sign. They are only *shown* in the coverage report
# (and only when the gloss really exists in the CSVs) — never applied. Confirm
# the sign matches (ASL-LEX / Lifeprint), then copy the ones you accept into
# config/gloss_aliases.yaml.
CURATED_HINTS: dict[str, list[str]] = {
    "GOODBYE": ["BYE"],
    "WORRIED": ["WORRY"],
    "AFRAID": ["SCARED"],
    "FOOD": ["EAT1", "EAT2"],
    "STORE": ["SHOP1", "SHOP2"],
    "SCHEDULE": ["CALENDAR1", "CALENDAR2", "APPOINTMENT"],
    "FALSE": ["FAKE", "LIE"],
    "MANAGER": ["BOSS"],
    "TASK": ["DUTY", "ASSIGN"],
    "MESSAGE": ["TEXT"],
    "ONLINE": ["INTERNET"],
    "VIDEO": ["FILM", "MOVIE1", "MOVIE2"],
    "RECEIVE": ["GET"],
    "EMPLOYEE": ["STAFF"],
}


def main() -> int:
    vocab_words, category_of = load_vocab(CONFIG_DIR / "vocab.yaml")
    aliases = load_aliases(CONFIG_DIR / "gloss_aliases.yaml")
    print(f"Target vocabulary: {len(vocab_words)} unique glosses")

    frames = []
    for s in SPLITS:
        df = pd.read_csv(
            DATASET_DIR / "splits" / f"{s}.csv",
            dtype=str,
            keep_default_na=False,
            na_values=[],
        )
        df["split"] = s
        frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    dataset_glosses = set(rows["Gloss"])
    print(f"Dataset glosses across official splits: {len(dataset_glosses)}")

    result = match_vocab(vocab_words, dataset_glosses, aliases)

    # ---- Select video rows for every matched dataset gloss -------------------
    selected = rows[rows["Gloss"].isin(result.dataset_to_target)].copy()
    selected["target"] = selected["Gloss"].map(result.dataset_to_target)
    selected = selected.rename(
        columns={
            "Video file": "video_file",
            "Gloss": "dataset_gloss",
            "Participant ID": "participant",
        }
    )[["video_file", "dataset_gloss", "target", "split", "participant"]]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    selected.to_csv(DATA_DIR / "selected_clips.csv", index=False)

    # ---- Training vocabulary = covered targets, sorted (stable class ids) ----
    training_vocab = sorted(result.matched)
    per_split_counts = {
        t: {
            s: int(((selected["target"] == t) & (selected["split"] == s)).sum())
            for s in SPLITS
        }
        for t in training_vocab
    }
    resolved = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "target_vocab_size": len(vocab_words),
        "training_vocab_size": len(training_vocab),
        "training_vocab": training_vocab,
        "variant_map": {t: result.matched[t] for t in training_vocab},
        "aliases_applied": {w: t for w, t in aliases.items() if w in result.matched},
        "missing": result.missing,
        "per_split_counts": per_split_counts,
    }
    with (DATA_DIR / "vocab_resolved.json").open("w", encoding="utf-8") as f:
        json.dump(resolved, f, indent=2)

    # ---- Coverage report -----------------------------------------------------
    lines = [
        "# Vocabulary coverage report",
        "",
        f"Generated: {resolved['generated']}",
        f"- Target vocabulary: **{len(vocab_words)}** glosses",
        f"- Covered by ASL Citizen (TRAINING vocabulary): **{len(training_vocab)}**",
        f"- Missing (need self-recording): **{len(result.missing)}**",
        f"- Selected videos: **{len(selected)}** "
        + str({s: int((selected['split'] == s).sum()) for s in SPLITS}),
        "",
        "## Covered glosses (per-split samples train/val/test, folded variants)",
        "",
        "| Target | Train | Val | Test | Dataset glosses folded in |",
        "|---|---|---|---|---|",
    ]
    for t in training_vocab:
        c = per_split_counts[t]
        variants = ", ".join(result.matched[t])
        lines.append(f"| {t} | {c['train']} | {c['val']} | {c['test']} | {variants} |")

    if result.invalid_aliases:
        lines += ["", "## INVALID alias targets (not present in the CSVs — fix these)", ""]
        for w, targets in result.invalid_aliases.items():
            lines.append(f"- {w}: {', '.join(targets)}")

    if result.missing:
        lines += [
            "",
            "## Unmatched vocab words — near-miss CSV glosses to consider for manual aliases",
            "",
            "Add true synonyms to config/gloss_aliases.yaml and re-run this script.",
            "Suggestions are substring hints only; verify the sign actually matches",
            "(e.g. on ASL-LEX / Lifeprint) before aliasing.",
            "",
        ]
        for w in result.missing:
            hints = suggest_near_misses(w, dataset_glosses)
            # curated synonym candidates, shown only if truly present in the CSVs
            curated = [g for g in CURATED_HINTS.get(w, []) if g in dataset_glosses]
            parts = []
            if curated:
                parts.append(f"likely synonyms: {', '.join(curated)}")
            if hints:
                parts.append(f"similar names: {', '.join(hints)}")
            hint_s = "; ".join(parts) if parts else "(no similar gloss found)"
            lines.append(f"- **{w}** ({category_of[w]}): {hint_s}")

    (REPORTS_DIR / "vocab_coverage.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- Missing glosses report ---------------------------------------------
    miss_lines = [
        "# Missing glosses",
        "",
        f"{len(result.missing)} target glosses have no ASL Citizen data (after",
        "variant folding and aliases). They must be SELF-RECORDED with",
        "`python tools\\record_sign.py --gloss <NAME>` before they can be",
        "recognized; until then the model simply does not know them (its output",
        "layer contains only the training vocabulary).",
        "",
    ]
    miss_lines += [f"- {w} ({category_of[w]})" for w in result.missing]
    (REPORTS_DIR / "missing_glosses.md").write_text("\n".join(miss_lines), encoding="utf-8")

    # ---- Console summary -----------------------------------------------------
    print()
    print(f"TRAINING vocabulary: {len(training_vocab)} / {len(vocab_words)} targets covered")
    print(f"Selected videos: {len(selected)} "
          f"(train {int((selected['split']=='train').sum())}, "
          f"val {int((selected['split']=='val').sum())}, "
          f"test {int((selected['split']=='test').sum())})")
    folded = {t: v for t, v in result.matched.items() if len(v) > 1}
    if folded:
        print(f"Variant foldings ({len(folded)}):")
        for t, v in sorted(folded.items()):
            print(f"  {t} <- {', '.join(v)}")
    if result.invalid_aliases:
        print("[ERROR] Invalid alias targets (not in CSVs):")
        for w, targets in result.invalid_aliases.items():
            print(f"  {w}: {', '.join(targets)}")
    if result.missing:
        print(f"Missing ({len(result.missing)}): {', '.join(result.missing)}")
    print()
    print(f"Reports: {REPORTS_DIR / 'vocab_coverage.md'}")
    print(f"         {REPORTS_DIR / 'missing_glosses.md'}")
    print(f"Data:    {DATA_DIR / 'selected_clips.csv'}")
    print(f"         {DATA_DIR / 'vocab_resolved.json'}")
    # Invalid aliases are a config error worth failing on (nothing else fails).
    return 1 if result.invalid_aliases else 0


if __name__ == "__main__":
    sys.exit(main())
