"""Measure where realtime latency actually comes from.

    python scripts\\latency_probe.py            # uses the webcam (~15 s)
    python scripts\\latency_probe.py --video X  # fall back to a video file

Reports, in order of the processing chain:
  1. camera frame interval (the webcam's own FPS ceiling)
  2. MediaPipe Holistic time per frame (the usual bottleneck)
  3. effective pipeline FPS = what the rolling buffer actually fills at
  4. classifier inference per window
  5. derived delays from config/inference.yaml: classification stride cadence,
     K-consecutive-window confirmation, and the time span the sequence_length
     buffer covers at the effective FPS.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import load_inference_config
from signbridge.keypoints import create_holistic, process_frame_bgr
from signbridge.realtime import load_model, open_camera

N_FRAMES = 120


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None,
                        help="measure on a video file instead of the webcam")
    parser.add_argument("--camera", type=int, default=None)
    args = parser.parse_args()

    import cv2

    cfg = load_inference_config()
    cam_cfg = cfg["camera"]

    # ---- 1+2: capture + MediaPipe timing ------------------------------------
    if args.video is not None:
        cap = cv2.VideoCapture(str(args.video))
        source = f"video file {args.video.name}"
    else:
        try:
            cap = open_camera(args.camera if args.camera is not None
                              else int(cam_cfg["index"]),
                              int(cam_cfg["width"]), int(cam_cfg["height"]))
            source = "webcam"
        except RuntimeError as exc:
            print(f"[WARN] {exc}")
            print("[WARN] Falling back requires --video <file>.")
            return 1

    holistic = create_holistic()
    capture_ms: list[float] = []
    mp_ms: list[float] = []
    loop_start = time.perf_counter()
    frames_done = 0
    while frames_done < N_FRAMES:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        process_frame_bgr(holistic, frame)
        t2 = time.perf_counter()
        # skip the first 10 frames: camera auto-exposure + model warmup
        if frames_done >= 10:
            capture_ms.append((t1 - t0) * 1000)
            mp_ms.append((t2 - t1) * 1000)
        frames_done += 1
    wall = time.perf_counter() - loop_start
    cap.release()
    holistic.close()
    if len(mp_ms) < 20:
        print("[FAIL] Could not read enough frames to measure.")
        return 1

    cap_med = statistics.median(capture_ms)
    mp_med = statistics.median(mp_ms)
    effective_fps = frames_done / wall

    # ---- 4: classifier window -----------------------------------------------
    model = load_model(cfg)
    window = np.zeros((model.sequence_length, 51, 2), dtype=np.float32)
    for _ in range(10):
        model.predict(window)
    infer_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.predict(window)
        infer_ms.append((time.perf_counter() - t0) * 1000)
    infer_med = statistics.median(infer_ms)

    # ---- 5: derived delays from the emission config -------------------------
    stride = int(cfg["window"]["classification_stride"])
    k = int(cfg["emission"]["consecutive_windows"])
    frame_period_ms = 1000.0 / effective_fps
    stride_ms = stride * frame_period_ms
    confirm_ms = k * stride_ms
    window_span_s = model.sequence_length / effective_fps

    print(f"\nSource: {source} | frames measured: {len(mp_ms)}")
    print("=" * 64)
    print(f"1. camera frame read        median {cap_med:6.1f} ms")
    print(f"2. MediaPipe per frame      median {mp_med:6.1f} ms")
    print(f"3. effective pipeline FPS   {effective_fps:6.1f} fps "
          f"({frame_period_ms:.0f} ms/frame)")
    print(f"4. classifier per window    median {infer_med:6.1f} ms "
          f"(device: {model.device})")
    print("-" * 64)
    print(f"5. derived emission delays at {effective_fps:.1f} fps:")
    print(f"   classification cadence   every {stride} frames = {stride_ms:6.0f} ms")
    print(f"   K-window confirmation    {k} x stride         = {confirm_ms:6.0f} ms")
    print(f"   buffer window span       {model.sequence_length} frames = "
          f"{window_span_s:6.2f} s of history")
    print("=" * 64)
    print("Reading the numbers:")
    print(" - After you FINISH a sign, the earliest possible emission is one")
    print("   stride tick + (K-1) more confirmations, plus the model needs the")
    print("   sign to occupy enough of the buffer to win — with a long window")
    print("   span, old frames dilute the sign and confidence rises late.")
    print(" - If effective FPS is well below the camera's native rate, MediaPipe")
    print("   is the bottleneck: every frame costs (2), and the buffer spans")
    print("   more wall-clock time, delaying confident windows.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
