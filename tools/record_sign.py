"""Record your own webcam samples for a gloss, in the exact training format.

    python tools\\record_sign.py --gloss EMERGENCY
    python tools\\record_sign.py --gloss EMERGENCY --samples 10

Used for (a) the glosses listed in reports/missing_glosses.md, and (b) extra
personal samples of any gloss for per-user fine-tuning (finetune.py).

Flow per sample: a 3-2-1 countdown, then recording runs while you sign; press
SPACE to stop the sample (or it auto-stops after --max-seconds). Keypoints are
extracted live with the SAME MediaPipe settings and normalization as the
dataset pipeline, pass the same quality gate, and are written to
data/personal/<GLOSS>/<timestamp>.npy plus data/personal/index.csv.

Keys during preview/recording:  SPACE start/stop sample, Q quit.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import DATA_DIR, config_hash
from signbridge.keypoints import (
    EXTRACTION_PARAMS,
    FrameNormalizer,
    create_holistic,
    process_frame_bgr,
    quality_gate,
)

PERSONAL_DIR = DATA_DIR / "personal"


def open_camera(index: int):
    """Open the webcam; fall back to the DirectShow backend on Windows."""
    import cv2

    cap = cv2.VideoCapture(index)
    if not cap.isOpened() or not cap.read()[0]:
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # Windows-specific backend
    if not cap.isOpened():
        print("[FAIL] Cannot open the webcam. Check that no other app is using it")
        print("       and that Settings > Privacy > Camera allows desktop apps.")
        return None
    return cap


def countdown(cap, seconds: int = 3) -> bool:
    """Show a 3-2-1 overlay so you can get into position. False = user quit."""
    import cv2

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        ok, frame = cap.read()
        if not ok:
            return False
        remaining = int(end - time.monotonic()) + 1
        cv2.putText(frame, str(remaining), (280, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 255), 8)
        cv2.imshow("record_sign", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False
    return True


def record_sample(cap, holistic, gloss: str, max_seconds: float) -> np.ndarray | None:
    """Record one sample; returns (T, 51, 2) keypoints or None on quit/failure."""
    import cv2

    normalizer = FrameNormalizer()
    frames: list[np.ndarray] = []
    total = 0
    hand_frames = 0
    start = time.monotonic()
    while time.monotonic() - start < max_seconds:
        ok, frame = cap.read()
        if not ok:
            break
        total += 1
        fr = process_frame_bgr(holistic, frame)
        if fr.left_present or fr.right_present:
            hand_frames += 1
            norm = normalizer(fr)
            if norm is not None:
                frames.append(norm)
        cv2.putText(frame, f"REC {gloss}  frames={len(frames)}  SPACE=stop", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("record_sign", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            break
        if key == ord("q"):
            return None

    reason = quality_gate(total, hand_frames, len(frames))
    if reason is not None:
        print(f"  [RETRY] sample failed the quality gate ({reason}) — make sure your")
        print("          hands and shoulders are fully visible and well lit.")
        return None
    return np.stack(frames).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gloss", required=True, help="gloss name, e.g. EMERGENCY")
    parser.add_argument("--samples", type=int, default=15,
                        help="how many samples to record (default 15; more = better)")
    parser.add_argument("--max-seconds", type=float, default=4.0,
                        help="auto-stop a sample after this long (default 4 s)")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    args = parser.parse_args()
    gloss = args.gloss.strip().upper()

    import cv2

    cap = open_camera(args.camera)
    if cap is None:
        return 1
    holistic = create_holistic()

    out_dir = PERSONAL_DIR / gloss
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = PERSONAL_DIR / "index.csv"
    write_header = not index_path.exists()

    print(f"Recording {args.samples} samples of {gloss}.")
    print("Tip: vary your speed and position slightly between samples; keep")
    print("     shoulders and both hands in frame. Q quits at any time.")

    saved = 0
    try:
        with index_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "npy", "target", "frames", "recorded", "config_hash",
            ])
            if write_header:
                writer.writeheader()
            while saved < args.samples:
                print(f"Sample {saved + 1}/{args.samples}: get ready...")
                if not countdown(cap):
                    break
                kp = record_sample(cap, holistic, gloss, args.max_seconds)
                if kp is None:
                    continue
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                npy = out_dir / f"{stamp}.npy"
                np.save(npy, kp)
                writer.writerow({
                    "npy": str(npy.relative_to(PERSONAL_DIR)),
                    "target": gloss,
                    "frames": kp.shape[0],
                    "recorded": datetime.now().isoformat(timespec="seconds"),
                    "config_hash": config_hash(EXTRACTION_PARAMS),
                })
                f.flush()
                saved += 1
                print(f"  [OK] saved {npy.name} ({kp.shape[0]} frames)")
    finally:
        cap.release()
        holistic.close()
        cv2.destroyAllWindows()

    print(f"\nDone: {saved} samples of {gloss} in {out_dir}")
    print("Next: include them in training with finetune.py (see README).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
