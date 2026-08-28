"""Extract keypoints for the Sem-Lex clips in the merged manifest.

    python scripts\\extract_semlex.py --workers 8

Identical MediaPipe configuration, landmark subset, normalization, zero-masking
and quality gate as the ASL Citizen pipeline (Sem-Lex's provided pose files are
NOT used — different keypoint convention). Differences from extract_keypoints:
  - reads data/merged_manifest.csv (semlex rows only; every role, since the
    held-out evaluation sets need keypoints too)
  - writes to data/<keypoints-semlex-hash8>/ (merge params in the hash)
  - stores a per-clip timestamp sidecar <id>.ts.npy (decoder ms per kept
    frame) because Sem-Lex .webm is variable-frame-rate; NOT used by default
  - unreadable/corrupt videos -> reports/unreadable_clips.csv, run continues
  - final summary compares the Sem-Lex skip rate against ASL Citizen's

Resumable; safe to Ctrl+C and re-run.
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

from signbridge.config import DATA_DIR, REPO_ROOT, REPORTS_DIR
from signbridge.keypoints import create_holistic, extract_clip
from signbridge.merge import MERGE_PARAMS, semlex_keypoints_dirname

SKIPPED_CSV = REPORTS_DIR / "skipped_clips_semlex.csv"
UNREADABLE_CSV = REPORTS_DIR / "unreadable_clips.csv"
ASLC_BASELINE_SKIP_RATE = 0.011  # measured on ASL Citizen (59+3+38)/10,735

_holistic: Any = None


def _init_worker() -> None:
    global _holistic
    _holistic = create_holistic()


def _process_one(task: tuple[str, str]) -> dict[str, Any]:
    video_rel, out_base = task
    result = extract_clip(_holistic, REPO_ROOT / video_rel)
    row: dict[str, Any] = {
        "video_path": video_rel,
        "total_frames": result.total_frames,
        "hand_frames": result.hand_frames,
        "valid_frames": result.valid_frames,
        "skip_reason": result.skip_reason or "",
    }
    if result.keypoints is not None:
        np.save(out_base + ".npy", result.keypoints)
        if result.timestamps_ms is not None:
            np.save(out_base + ".ts.npy", result.timestamps_ms)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 2))
    parser.add_argument("--limit", type=int, default=0, help="smoke-test cap")
    args = parser.parse_args()

    manifest_path = DATA_DIR / "merged_manifest.csv"
    if not manifest_path.exists():
        print("[FAIL] data\\merged_manifest.csv not found — run scripts\\build_merge_manifest.py first.")
        return 1
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    sem = manifest[manifest["corpus"] == "semlex"]
    if args.limit:
        sem = sem.head(args.limit)

    out_dir = DATA_DIR / semlex_keypoints_dirname()
    manifest_json = out_dir / "manifest.json"
    if manifest_json.exists():
        with manifest_json.open("r", encoding="utf-8") as f:
            if json.load(f).get("dirname") != out_dir.name:
                print(f"[FAIL] {out_dir} was produced with different merge params.")
                return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    with manifest_json.open("w", encoding="utf-8") as f:
        json.dump({"dirname": out_dir.name, "merge_params": MERGE_PARAMS,
                   "created": datetime.now().isoformat(timespec="seconds")}, f, indent=2)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    previously_skipped: set[str] = set()
    if SKIPPED_CSV.exists():
        previously_skipped = set(
            pd.read_csv(SKIPPED_CSV, dtype=str, keep_default_na=False)["video_path"])
    if UNREADABLE_CSV.exists():
        previously_skipped |= set(
            pd.read_csv(UNREADABLE_CSV, dtype=str, keep_default_na=False)["video_path"])

    todo: list[tuple[str, str]] = []
    done = 0
    for r in sem.itertuples(index=False):
        out_base = str(out_dir / Path(r.npy).stem)
        if Path(out_base + ".npy").exists() or r.video_path in previously_skipped:
            done += 1
        else:
            todo.append((r.video_path, out_base))
    print(f"Sem-Lex clips in manifest: {len(sem)} | done/skipped: {done} | to process: {len(todo)}")
    print(f"Output: {out_dir} | workers: {args.workers}")

    skips: list[dict[str, Any]] = []
    unreadable: list[dict[str, Any]] = []
    if todo:
        with mp.Pool(processes=args.workers, initializer=_init_worker) as pool:
            for row in tqdm(pool.imap_unordered(_process_one, todo, chunksize=4),
                            total=len(todo), desc="semlex", unit="clip", smoothing=0.05):
                if row["skip_reason"] in ("cannot_open_video", "no_readable_frames"):
                    unreadable.append(row)
                elif row["skip_reason"]:
                    skips.append(row)

    for path, rows, fields in (
        (SKIPPED_CSV, skips, ["video_path", "total_frames", "hand_frames",
                              "valid_frames", "skip_reason"]),
        (UNREADABLE_CSV, unreadable, ["video_path", "skip_reason"]),
    ):
        if rows:
            header = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if header:
                    w.writeheader()
                for row in rows:
                    w.writerow({k: row[k] for k in fields})

    extracted = sum(1 for r in sem.itertuples(index=False)
                    if (out_dir / r.npy).exists())
    n_skip = len(sem) - extracted
    rate = n_skip / max(len(sem), 1)
    print(f"\n[Sem-Lex summary] extracted {extracted}/{len(sem)} "
          f"(skip rate {rate:.1%}; quality-gated {len(skips)} this run, "
          f"unreadable {len(unreadable)} this run)")
    print(f"[ASL Citizen baseline] skip rate {ASLC_BASELINE_SKIP_RATE:.1%}")
    if rate > 3 * ASLC_BASELINE_SKIP_RATE and n_skip > 50:
        print("[STOP] Sem-Lex skip rate diverges sharply from ASL Citizen's — "
              "investigate reports\\skipped_clips_semlex.csv before training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
