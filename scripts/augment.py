"""Augmentation preview / self-test on a real extracted clip.

    python scripts\\augment.py                 # first clip of the newest keypoints dir
    python scripts\\augment.py --npy <path>    # a specific clip

The augmentations themselves live in signbridge/augment.py and run on-the-fly
inside the training DataLoader; this CLI applies each one to a real clip and
prints shape / displacement / mask-preservation checks so you can sanity-check
settings from config/train.yaml before training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.augment import (
    augment_sequence,
    horizontal_flip,
    landmark_dropout,
    spatial_jitter,
    temporal_crop,
    temporal_stretch,
)
from signbridge.config import DATA_DIR, load_train_config
from signbridge.keypoints import LEFT_SLICE, RIGHT_SLICE


def find_default_clip() -> Path | None:
    for kp_dir in sorted(DATA_DIR.glob("keypoints-*"), reverse=True):
        clips = sorted(kp_dir.glob("*.npy"))
        if clips:
            return clips[0]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npy", type=Path, default=None, help="clip to preview")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    npy = args.npy or find_default_clip()
    if npy is None or not npy.exists():
        print("[FAIL] No extracted clip found — run scripts\\extract_keypoints.py first,")
        print("       or pass --npy <path to a .npy clip>.")
        return 1

    cfg = load_train_config()["augment"]
    rng = np.random.default_rng(args.seed)
    seq = np.load(npy)
    print(f"Clip: {npy.name}  shape={seq.shape}  (frames, landmarks, xy)")

    crop = temporal_crop(seq, float(cfg["temporal_crop"]), rng)
    print(f"temporal_crop({cfg['temporal_crop']}):    {seq.shape[0]} -> {crop.shape[0]} frames")

    stretch = temporal_stretch(seq, tuple(cfg["temporal_stretch"]), rng)
    print(f"temporal_stretch{tuple(cfg['temporal_stretch'])}: {seq.shape[0]} -> {stretch.shape[0]} frames")

    jit = spatial_jitter(seq, float(cfg["rotate_deg"]), tuple(cfg["scale"]),
                         float(cfg["translate"]), rng)
    disp = float(np.abs(jit - seq)[seq != 0].mean()) if np.any(seq != 0) else 0.0
    print(f"spatial_jitter:          mean landmark displacement {disp:.4f} (normalized units)")

    flip = horizontal_flip(seq)
    left_zero = ~np.any(seq[:, LEFT_SLICE] != 0, axis=(1, 2))
    right_zero_after = ~np.any(flip[:, RIGHT_SLICE] != 0, axis=(1, 2))
    swap_ok = bool(np.array_equal(left_zero, right_zero_after))
    print(f"horizontal_flip:         hand-swap zero-mask preserved: {swap_ok}")

    drop = landmark_dropout(seq, float(cfg["landmark_dropout"]), rng)
    dropped = float((np.all(drop == 0, axis=2) & ~np.all(seq == 0, axis=2)).mean())
    print(f"landmark_dropout({cfg['landmark_dropout']}): {dropped:.1%} of real landmarks zeroed")

    full = augment_sequence(seq, cfg, rng)
    print(f"full pipeline:           output shape {full.shape}, finite: {bool(np.isfinite(full).all())}")
    print("\n[OK] augmentation self-test complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
