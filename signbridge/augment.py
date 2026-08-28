"""Keypoint-space augmentations, applied on-the-fly to TRAINING samples.

Augmentation shows the model slightly-varied copies of each clip (a bit rotated,
faster, shifted, mirrored...) so it learns the *sign*, not the exact pixels of
one signer — the standard cure for overfitting on small datasets.

All functions take/return (T, 51, 2) float32 arrays in normalized coordinates
and preserve the zero-mask convention: landmarks that are exactly all-zero
(missing hands) stay all-zero through every transform.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .keypoints import LEFT_SLICE, POSE_LR_PAIRS, POSE_SLICE, RIGHT_SLICE


def _hand_mask(seq: np.ndarray) -> np.ndarray:
    """(T, 51, 1) bool: True where a landmark is 'real' (not a zero-masked hand)."""
    present = np.ones(seq.shape[:2], dtype=bool)
    left_missing = ~np.any(seq[:, LEFT_SLICE] != 0.0, axis=(1, 2))
    right_missing = ~np.any(seq[:, RIGHT_SLICE] != 0.0, axis=(1, 2))
    present[left_missing, LEFT_SLICE] = False
    present[right_missing, RIGHT_SLICE] = False
    return present[..., None]


def temporal_crop(seq: np.ndarray, keep: float, rng: np.random.Generator) -> np.ndarray:
    """Keep a random contiguous `keep` fraction of the frames (e.g. 90%)."""
    t = seq.shape[0]
    new_t = max(2, int(round(t * keep)))
    if new_t >= t:
        return seq
    start = int(rng.integers(0, t - new_t + 1))
    return seq[start : start + new_t]


def temporal_stretch(
    seq: np.ndarray, factor_range: tuple[float, float], rng: np.random.Generator
) -> np.ndarray:
    """Randomly speed up / slow down the clip by resampling its length."""
    from .keypoints import resample_sequence

    factor = float(rng.uniform(*factor_range))
    new_t = max(2, int(round(seq.shape[0] * factor)))
    return resample_sequence(seq, new_t)


def spatial_jitter(
    seq: np.ndarray,
    rotate_deg: float,
    scale_range: tuple[float, float],
    translate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """One random rotation + zoom + shift applied to the whole clip.

    A single transform for the whole clip (not per frame) mimics a different
    camera angle/position, which is what varies between real recordings.
    """
    theta = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg))
    scale = rng.uniform(*scale_range)
    cos, sin = np.cos(theta) * scale, np.sin(theta) * scale
    rot = np.array([[cos, -sin], [sin, cos]], dtype=np.float32)
    shift = rng.uniform(-translate, translate, size=(1, 1, 2)).astype(np.float32)
    mask = _hand_mask(seq)
    out = seq @ rot.T + shift
    return np.where(mask, out, 0.0).astype(np.float32)


def horizontal_flip(seq: np.ndarray) -> np.ndarray:
    """Mirror the signer left<->right, CORRECTLY swapping the two hands.

    Mirroring x alone would leave "left hand" data in the right-hand slots, so
    we also swap the hand blocks and the paired pose landmarks (L/R shoulder,
    elbow, wrist, hip). Zero-masks travel with their hand.
    """
    out = seq.copy()
    out[..., 0] = -out[..., 0]  # mirror the x axis (centered at torso => negate)
    left, right = out[:, LEFT_SLICE].copy(), out[:, RIGHT_SLICE].copy()
    out[:, LEFT_SLICE], out[:, RIGHT_SLICE] = right, left
    pose = out[:, POSE_SLICE]
    for l_i, r_i in POSE_LR_PAIRS:
        pose[:, [l_i, r_i]] = pose[:, [r_i, l_i]]
    # A zero-masked hand must stay exactly zero (its x was negated to -0.0).
    return np.where(_hand_mask(out), out, 0.0).astype(np.float32)


def landmark_dropout(seq: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """Zero random individual landmarks with probability p (sensor-noise sim)."""
    drop = rng.random(seq.shape[:2]) < p
    out = seq.copy()
    out[drop] = 0.0
    return out


def augment_sequence(
    seq: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator
) -> np.ndarray:
    """Apply the full augmentation pipeline per config/train.yaml `augment:`."""
    if not cfg.get("enabled", True):
        return seq
    seq = temporal_crop(seq, float(cfg["temporal_crop"]), rng)
    seq = temporal_stretch(seq, tuple(cfg["temporal_stretch"]), rng)
    seq = spatial_jitter(
        seq,
        float(cfg["rotate_deg"]),
        tuple(cfg["scale"]),
        float(cfg["translate"]),
        rng,
    )
    if rng.random() < float(cfg["hflip_prob"]):
        seq = horizontal_flip(seq)
    seq = landmark_dropout(seq, float(cfg["landmark_dropout"]), rng)
    return seq
