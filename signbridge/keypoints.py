"""Keypoint extraction core: MediaPipe Holistic -> normalized landmark arrays.

Shared by the offline extraction script, the realtime webcam loop, and the
self-recording tool, so every part of the system sees identical features.

Per frame we keep 51 landmarks, each as (x, y):
  [ 0:21]  left-hand landmarks   (21)   — all-zero when the hand is not detected
  [21:42]  right-hand landmarks  (21)   — all-zero when the hand is not detected
  [42:51]  upper-body pose subset (9): nose, L/R shoulder, L/R elbow,
           L/R wrist, L/R hip

Normalization (the same trick as "resize every face photo to the same size"):
  1. center: subtract the torso center (mean of both shoulders and both hips)
     so the signer's position in the camera frame doesn't matter;
  2. scale: divide by shoulder width so the signer's distance from the camera
     doesn't matter.
After normalization, missing hands are zero-masked (all-zero block), which the
model learns to read as "hand not visible".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---- Layout constants (imported by augmentation, model, realtime) -----------
NUM_HAND = 21
LEFT_SLICE = slice(0, 21)
RIGHT_SLICE = slice(21, 42)
POSE_SLICE = slice(42, 51)
NUM_LANDMARKS = 51
NUM_COORDS = 2
FEATURE_DIM = NUM_LANDMARKS * NUM_COORDS  # 102, the model's per-frame input size

# MediaPipe pose indices for our subset: nose, shoulders, elbows, wrists, hips.
POSE_SUBSET: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 23, 24)
# Positions of L/R pairs inside the pose subset (for horizontal-flip swapping):
# (L shoulder=1, R shoulder=2), (L elbow=3, R elbow=4), (L wrist=5, R wrist=6),
# (L hip=7, R hip=8). MediaPipe: 11=L shoulder, 12=R shoulder, etc.
POSE_LR_PAIRS: tuple[tuple[int, int], ...] = ((1, 2), (3, 4), (5, 6), (7, 8))

# ---- Extraction parameters (hashed into the output directory name) ----------
EXTRACTION_PARAMS: dict[str, Any] = {
    "version": 2,
    "hand_ratio_scope": "active_span",
    "landmarks": "left21+right21+pose9(xy)",
    "pose_subset": list(POSE_SUBSET),
    "model_complexity": 1,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
    "normalize": "torso_center/shoulder_width",
    "max_frames": 400,
    "quality_gate": {"min_hand_frame_ratio": 0.4, "min_valid_frames": 8},
}

MIN_HAND_FRAME_RATIO: float = 0.4
MIN_VALID_FRAMES: int = 8
MAX_FRAMES: int = 400
# Guard against degenerate shoulder widths (signer sideways / detector glitch).
_MIN_SCALE = 1e-3


def create_holistic() -> Any:
    """Create a MediaPipe Holistic instance (one per process/thread).

    Imported lazily so modules that only *consume* .npy files never need
    mediapipe installed (e.g. training on another machine).
    """
    import mediapipe as mp

    return mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=EXTRACTION_PARAMS["model_complexity"],
        min_detection_confidence=EXTRACTION_PARAMS["min_detection_confidence"],
        min_tracking_confidence=EXTRACTION_PARAMS["min_tracking_confidence"],
        refine_face_landmarks=False,
    )


@dataclass
class FrameResult:
    """Raw landmarks for one frame, before sequence-level normalization."""

    points: np.ndarray  # (51, 2) float32, image-normalized coords ([0,1] range)
    left_present: bool
    right_present: bool
    pose_present: bool


def landmarks_from_result(result: Any) -> FrameResult:
    """Convert one MediaPipe Holistic result into our fixed 51x2 layout."""
    pts = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    left = result.left_hand_landmarks
    right = result.right_hand_landmarks
    pose = result.pose_landmarks
    if left is not None:
        pts[LEFT_SLICE] = [(lm.x, lm.y) for lm in left.landmark]
    if right is not None:
        pts[RIGHT_SLICE] = [(lm.x, lm.y) for lm in right.landmark]
    if pose is not None:
        all_pose = pose.landmark
        pts[POSE_SLICE] = [(all_pose[i].x, all_pose[i].y) for i in POSE_SUBSET]
    return FrameResult(
        points=pts,
        left_present=left is not None,
        right_present=right is not None,
        pose_present=pose is not None,
    )


def process_frame_bgr(holistic: Any, frame_bgr: np.ndarray) -> FrameResult:
    """Run MediaPipe on one BGR (OpenCV) frame."""
    import cv2

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False  # mediapipe fast path
    return landmarks_from_result(holistic.process(rgb))


class FrameNormalizer:
    """Stateful per-sequence normalizer (torso center + shoulder width).

    Stateful because a frame can lose the pose momentarily; we then reuse the
    last valid center/scale instead of producing garbage coordinates.
    """

    def __init__(self) -> None:
        self._center: np.ndarray | None = None
        self._scale: float | None = None

    def __call__(self, fr: FrameResult) -> np.ndarray | None:
        """Normalize one frame; None if no center/scale is known yet."""
        pts = fr.points
        if fr.pose_present:
            pose = pts[POSE_SLICE]
            shoulders = pose[[1, 2]]  # L, R shoulder in our subset
            hips = pose[[7, 8]]
            scale = float(np.linalg.norm(shoulders[0] - shoulders[1]))
            if scale > _MIN_SCALE:
                self._center = np.concatenate([shoulders, hips]).mean(axis=0)
                self._scale = scale
        if self._center is None or self._scale is None:
            return None
        out = (pts - self._center) / self._scale
        # Zero-mask hands that were not detected (AFTER normalization, so a
        # missing hand is exactly zero, not "zero minus center").
        if not fr.left_present:
            out[LEFT_SLICE] = 0.0
        if not fr.right_present:
            out[RIGHT_SLICE] = 0.0
        return out.astype(np.float32)


@dataclass
class ClipExtraction:
    """Result of extracting one whole video clip."""

    keypoints: np.ndarray | None  # (T, 51, 2) or None when gated out
    total_frames: int
    hand_frames: int              # frames with >=1 hand detected
    valid_frames: int             # frames with pose known AND >=1 hand
    skip_reason: str | None       # None = passed the quality gate
    # Decoder timestamps (ms) of the kept frames, aligned with `keypoints`.
    # Needed for variable-frame-rate sources (Sem-Lex .webm), where frame
    # index is not proportional to time. None when the clip was gated out.
    timestamps_ms: np.ndarray | None = None


def quality_gate(
    total: int, hand_frames: int, valid_frames: int, active_span: int | None = None
) -> str | None:
    """Return a skip reason, or None if the clip passes.

    Rejects clips where MediaPipe barely saw the hands — training on them would
    teach the model from noise. The 40% hand-frame ratio is measured over the
    ACTIVE SPAN (first to last frame with a detected hand) when provided:
    ASL Citizen clips have long idle lead-in/lead-out with hands out of view,
    which says nothing about detection quality during the sign itself.
    """
    if total == 0:
        return "no_readable_frames"
    if hand_frames == 0:
        return "no_hands_detected"
    span = active_span if active_span is not None else total
    if hand_frames / span < MIN_HAND_FRAME_RATIO:
        return f"hand_ratio_{hand_frames}/{span}<{MIN_HAND_FRAME_RATIO}"
    if valid_frames < MIN_VALID_FRAMES:
        return f"valid_frames_{valid_frames}<{MIN_VALID_FRAMES}"
    return None


def extract_clip(holistic: Any, video_path: Path) -> ClipExtraction:
    """Extract normalized keypoints for every frame of one video file.

    Only frames with a known normalization (pose seen at least once) AND at
    least one detected hand are kept — idle lead-in/lead-out frames carry no
    sign information.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return ClipExtraction(None, 0, 0, 0, "cannot_open_video")

    normalizer = FrameNormalizer()
    frames: list[np.ndarray] = []
    stamps: list[float] = []
    total = 0
    hand_frames = 0
    first_hand: int | None = None
    last_hand = 0
    try:
        while total < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            total += 1
            # Decoder timestamp of this frame (ms). Reliable even for VFR
            # sources whose FPS metadata is garbage; costs nothing to read.
            t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            fr = process_frame_bgr(holistic, frame)
            if fr.left_present or fr.right_present:
                hand_frames += 1
                if first_hand is None:
                    first_hand = total
                last_hand = total
                norm = normalizer(fr)
                if norm is not None:
                    frames.append(norm)
                    stamps.append(t_ms)
    finally:
        cap.release()

    valid = len(frames)
    active_span = (last_hand - first_hand + 1) if first_hand is not None else 0
    reason = quality_gate(total, hand_frames, valid, active_span)
    if reason is not None:
        return ClipExtraction(None, total, hand_frames, valid, reason)
    return ClipExtraction(
        np.stack(frames).astype(np.float32), total, hand_frames, valid, None,
        timestamps_ms=np.asarray(stamps, dtype=np.float64),
    )


def resample_sequence(seq: np.ndarray, length: int) -> np.ndarray:
    """Resample a (T, 51, 2) sequence to exactly `length` frames.

    Uses evenly spaced linear interpolation along time — like stretching or
    squeezing a video to a fixed duration. Handles T==1 by repetition.
    """
    t = seq.shape[0]
    if t == length:
        return seq.astype(np.float32)
    if t == 1:
        return np.repeat(seq, length, axis=0).astype(np.float32)
    # Positions in the source clip we want to sample at:
    src = np.linspace(0.0, t - 1.0, num=length)
    lo = np.floor(src).astype(np.int64)
    hi = np.minimum(lo + 1, t - 1)
    frac = (src - lo).astype(np.float32).reshape(-1, 1, 1)
    out = seq[lo] * (1.0 - frac) + seq[hi] * frac
    return out.astype(np.float32)
