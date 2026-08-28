"""OPTIONAL: delete raw ASL Citizen videos after keypoint extraction is verified.

    python scripts\\cleanup_videos.py            # dry run: shows what WOULD happen
    python scripts\\cleanup_videos.py --confirm  # actually deletes

Only deletes when a keypoint folder exists whose index.csv covers every selected
clip (extracted or logged as quality-gated). Deletion is PERMANENT — recovering
the videos would require re-downloading ASL Citizen (~40+ GB). Off by default.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import DATA_DIR, DATASET_DIR, REPORTS_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true",
                        help="actually delete (without this flag: dry run)")
    parser.add_argument("--keypoints-dir", type=Path, default=None,
                        help="keypoint folder to verify against (default: newest data/keypoints-*)")
    args = parser.parse_args()

    kp_dirs = sorted(DATA_DIR.glob("keypoints-*"))
    kp_dir = args.keypoints_dir or (kp_dirs[-1] if kp_dirs else None)
    if kp_dir is None or not (kp_dir / "index.csv").exists():
        print("[FAIL] No keypoint folder with an index.csv found — extract first.")
        return 1

    selected = pd.read_csv(DATA_DIR / "selected_clips.csv", dtype=str, keep_default_na=False)
    index = pd.read_csv(kp_dir / "index.csv", dtype=str, keep_default_na=False)
    skipped: set[str] = set()
    skipped_csv = REPORTS_DIR / "skipped_clips.csv"
    if skipped_csv.exists():
        skipped = set(pd.read_csv(skipped_csv, dtype=str, keep_default_na=False)["video_file"])

    unaccounted = set(selected["video_file"]) - set(index["video_file"]) - skipped
    if unaccounted:
        print(f"[FAIL] {len(unaccounted)} selected clips are neither extracted nor")
        print("       quality-gated — extraction is incomplete. Refusing to delete.")
        return 1

    videos = [p for p in (DATASET_DIR / "videos").iterdir() if p.is_file()]
    total_gb = sum(p.stat().st_size for p in videos) / 1e9
    print(f"Verified: all {len(selected)} selected clips accounted for in {kp_dir}.")
    print(f"Videos folder: {len(videos)} files, {total_gb:.1f} GB.")

    if not args.confirm:
        print("\nDRY RUN — nothing deleted. To permanently delete every raw video:")
        print("    python scripts\\cleanup_videos.py --confirm")
        return 0

    print("\nDeleting raw videos ... (permanent)")
    for p in videos:
        p.unlink()
    print(f"[OK] Deleted {len(videos)} files, freed ~{total_gb:.1f} GB.")
    print("     Keypoints and metadata are untouched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
