"""First data step: verify the ASL Citizen extraction is complete.

    python scripts\\verify_dataset.py

Checks that every video referenced in splits/{train,val,test}.csv exists in
videos/, reports per-split counts, missing files, and extra files not referenced
by any CSV. Exits non-zero with a clear list if anything referenced is missing
(the archive was extracted manually and may be incomplete).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow "python scripts\verify_dataset.py" without installing the package first.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import DATASET_DIR, REPORTS_DIR

SPLITS = ("train", "val", "test")


def load_split(split: str) -> pd.DataFrame:
    """Load one official split CSV, tolerating NA in the ASL-LEX Code column."""
    path = DATASET_DIR / "splits" / f"{split}.csv"
    if not path.exists():
        print(f"[FAIL] Missing split file: {path}")
        sys.exit(1)
    # keep_default_na=False on string columns we rely on; ASL-LEX Code may be NA.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    required = {"Participant ID", "Video file", "Gloss"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        print(f"[FAIL] {path} lacks required columns: {sorted(missing_cols)}")
        sys.exit(1)
    df["split"] = split
    return df


def main() -> int:
    videos_dir = DATASET_DIR / "videos"
    if not videos_dir.is_dir():
        print(f"[FAIL] Videos directory not found: {videos_dir}")
        return 1

    frames = [load_split(s) for s in SPLITS]
    all_rows = pd.concat(frames, ignore_index=True)

    print("Per-split reference counts:")
    for s in SPLITS:
        sub = all_rows[all_rows["split"] == s]
        print(
            f"  {s:5s}: {len(sub):6d} videos, "
            f"{sub['Gloss'].nunique():5d} glosses, "
            f"{sub['Participant ID'].nunique():3d} signers"
        )

    # Set of files actually on disk (flat directory, exact-name matching).
    on_disk = {p.name for p in videos_dir.iterdir() if p.is_file()}
    referenced = set(all_rows["Video file"])

    missing = sorted(referenced - on_disk)
    extra = sorted(on_disk - referenced)

    print(f"\nOn disk: {len(on_disk)} files | referenced by CSVs: {len(referenced)}")
    print(f"Missing (referenced but not on disk): {len(missing)}")
    print(f"Extra   (on disk but never referenced): {len(extra)}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if extra:
        extra_path = REPORTS_DIR / "extra_files.txt"
        extra_path.write_text("\n".join(extra), encoding="utf-8")
        print(f"  extra-file list written to {extra_path}")

    # Duplicate references would break the join-by-filename contract.
    dupes = all_rows["Video file"][all_rows["Video file"].duplicated()].unique()
    if len(dupes):
        print(f"[WARN] {len(dupes)} video files referenced more than once across CSVs")

    if missing:
        missing_path = REPORTS_DIR / "missing_files.txt"
        missing_path.write_text("\n".join(missing), encoding="utf-8")
        print(f"\n[FAIL] {len(missing)} referenced videos are MISSING from videos\\.")
        print(f"       Full list: {missing_path}. First 20:")
        for name in missing[:20]:
            print(f"         {name}")
        print("       The archive extraction is incomplete — re-extract before continuing.")
        return 1

    print("\n[OK] Dataset verified: every referenced video exists.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
