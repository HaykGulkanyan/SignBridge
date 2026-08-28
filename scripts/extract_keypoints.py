"""Extract MediaPipe keypoints for every selected clip (multiprocessing, resumable).

    python scripts\\extract_keypoints.py            # default hashed output dir
    python scripts\\extract_keypoints.py --workers 6
    python scripts\\extract_keypoints.py --limit 20  # smoke test

Reads data/selected_clips.csv (from filter_vocab.py), writes one .npy per clip
plus manifest.json and index.csv into data/keypoints-<confighash8>/. The hash
covers every extraction-relevant parameter, so changed settings land in a new
folder; re-running against a folder with a DIFFERENT hash is refused.

Resumable: already-extracted clips (existing .npy) and previously gated-out
clips (reports/skipped_clips.csv) are skipped on re-run — Ctrl+C is safe.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import DATA_DIR, DATASET_DIR, REPORTS_DIR, config_hash
from signbridge.keypoints import EXTRACTION_PARAMS, create_holistic, extract_clip

SKIPPED_CSV = REPORTS_DIR / "skipped_clips.csv"

# One MediaPipe Holistic per worker process (created once, reused for all its clips).
_worker_holistic: Any = None


def _init_worker() -> None:
    global _worker_holistic
    _worker_holistic = create_holistic()


def _process_one(task: tuple[str, str, str]) -> dict[str, Any]:
    """Worker: extract one clip. task = (video_file, out_npy_path, video_dir)."""
    video_file, out_npy, video_dir = task
    result = extract_clip(_worker_holistic, Path(video_dir) / video_file)
    row: dict[str, Any] = {
        "video_file": video_file,
        "total_frames": result.total_frames,
        "hand_frames": result.hand_frames,
        "valid_frames": result.valid_frames,
        "skip_reason": result.skip_reason or "",
    }
    if result.keypoints is not None:
        np.save(out_npy, result.keypoints)
        row["npy"] = Path(out_npy).name
    else:
        row["npy"] = ""
    return row


def npy_name(video_file: str) -> str:
    """Per-clip output filename: the video filename with .npy instead of .mp4."""
    return Path(video_file).stem + ".npy"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default: data/keypoints-<confighash8>)")
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2),
                        help="worker processes (default: CPU cores - 2)")
    parser.add_argument("--limit", type=int, default=0,
                        help="only process the first N clips (0 = all; for smoke tests)")
    args = parser.parse_args()

    selected_path = DATA_DIR / "selected_clips.csv"
    if not selected_path.exists():
        print(f"[FAIL] {selected_path} not found — run scripts\\filter_vocab.py first.")
        return 1
    clips = pd.read_csv(selected_path, dtype=str, keep_default_na=False)
    if args.limit:
        clips = clips.head(args.limit)

    cfg_hash = config_hash(EXTRACTION_PARAMS)
    out_dir: Path = args.out or DATA_DIR / f"keypoints-{cfg_hash}"
    manifest_path = out_dir / "manifest.json"

    # ---- Hash guard: never mix keypoints from different extraction settings --
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("config_hash") != cfg_hash:
            print(f"[FAIL] {out_dir} holds keypoints extracted with DIFFERENT settings")
            print(f"       (folder hash {existing.get('config_hash')} vs current {cfg_hash}).")
            print("       Use a fresh output directory: --out data\\keypoints-" + cfg_hash)
            return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config_hash": cfg_hash,
                "extraction_params": EXTRACTION_PARAMS,
                "created": datetime.now().isoformat(timespec="seconds"),
                "source": str(selected_path),
            },
            f,
            indent=2,
        )

    # ---- Resume bookkeeping --------------------------------------------------
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    previously_skipped: set[str] = set()
    if SKIPPED_CSV.exists():
        prev = pd.read_csv(SKIPPED_CSV, dtype=str, keep_default_na=False)
        previously_skipped = set(prev["video_file"])

    todo: list[tuple[str, str, str]] = []
    done = 0
    video_dir = str(DATASET_DIR / "videos")
    for video_file in clips["video_file"]:
        if (out_dir / npy_name(video_file)).exists():
            done += 1
        elif video_file in previously_skipped:
            done += 1
        else:
            todo.append((video_file, str(out_dir / npy_name(video_file)), video_dir))

    print(f"Selected clips: {len(clips)} | already done/skipped: {done} | to process: {len(todo)}")
    print(f"Output: {out_dir} (config hash {cfg_hash}) | workers: {args.workers}")

    # ---- Extraction ----------------------------------------------------------
    new_skips: list[dict[str, Any]] = []
    if todo:
        # tqdm shows progress, speed, and ETA. imap_unordered = results as they
        # finish; each Windows worker re-imports this module, hence the
        # __main__ guard at the bottom is mandatory.
        with mp.Pool(processes=args.workers, initializer=_init_worker) as pool:
            for row in tqdm(
                pool.imap_unordered(_process_one, todo, chunksize=4),
                total=len(todo), desc="extracting", unit="clip", smoothing=0.05,
            ):
                if row["skip_reason"]:
                    new_skips.append(row)

    if new_skips:
        write_header = not SKIPPED_CSV.exists()
        with SKIPPED_CSV.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "video_file", "total_frames", "hand_frames", "valid_frames", "skip_reason",
            ])
            if write_header:
                w.writeheader()
            for row in new_skips:
                w.writerow({k: row[k] for k in w.fieldnames})

    # ---- Rebuild index.csv from what is actually on disk ---------------------
    print("Building index.csv ...")
    index_rows: list[dict[str, Any]] = []
    missing_after = 0
    for r in clips.itertuples(index=False):
        npy = out_dir / npy_name(r.video_file)
        if not npy.exists():
            missing_after += 1
            continue
        arr = np.load(npy, mmap_mode="r")
        index_rows.append({
            "video_file": r.video_file,
            "npy": npy.name,
            "target": r.target,
            "dataset_gloss": r.dataset_gloss,
            "split": r.split,
            "participant": r.participant,
            "frames": int(arr.shape[0]),
        })
    index_df = pd.DataFrame(index_rows)
    index_df.to_csv(out_dir / "index.csv", index=False)

    n_skip_total = missing_after
    print()
    print(f"[OK] Extracted clips indexed: {len(index_df)}")
    print(f"     Quality-gated / unprocessed: {n_skip_total} "
          f"(reasons in {SKIPPED_CSV})")
    if len(index_df):
        by_split = index_df.groupby("split")["npy"].count().to_dict()
        print(f"     Per split: {by_split}")
    print(f"     Manifest: {manifest_path}")
    print()
    print("Optional cleanup (NOT run automatically): once training works, the raw")
    print("videos (~several 10s of GB) can be deleted, keeping only keypoints:")
    print("    python scripts\\cleanup_videos.py --confirm")
    print("WARNING: deletion is permanent; re-extraction would need a re-download.")
    return 0


if __name__ == "__main__":
    # Required on Windows: without this guard every worker process would re-run
    # the whole script instead of just importing it.
    main_exit = main()
    sys.exit(main_exit)
