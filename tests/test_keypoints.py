"""Frame normalization, resampling, and quality-gate logic."""
from __future__ import annotations

import numpy as np
import pytest

from signbridge.keypoints import (
    LEFT_SLICE,
    NUM_COORDS,
    NUM_LANDMARKS,
    POSE_SLICE,
    RIGHT_SLICE,
    FrameNormalizer,
    FrameResult,
    quality_gate,
    resample_sequence,
)


def make_frame(
    left: bool = True, right: bool = True, pose: bool = True
) -> FrameResult:
    """A synthetic frame: shoulders 0.2 apart, torso center at (0.5, 0.45)."""
    pts = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
    if pose:
        pose_pts = np.zeros((9, 2), dtype=np.float32)
        pose_pts[0] = (0.5, 0.2)     # nose
        pose_pts[1] = (0.4, 0.3)     # L shoulder
        pose_pts[2] = (0.6, 0.3)     # R shoulder
        pose_pts[7] = (0.45, 0.6)    # L hip
        pose_pts[8] = (0.55, 0.6)    # R hip
        pts[POSE_SLICE] = pose_pts
    if left:
        pts[LEFT_SLICE] = 0.5, 0.45  # exactly the torso center
    if right:
        pts[RIGHT_SLICE] = 0.7, 0.45  # one shoulder-width right of center
    return FrameResult(points=pts, left_present=left, right_present=right,
                       pose_present=pose)


class TestFrameNormalizer:
    def test_center_and_scale(self) -> None:
        out = FrameNormalizer()(make_frame())
        assert out is not None
        # Left hand sat at the torso center -> exactly 0 after centering.
        np.testing.assert_allclose(out[LEFT_SLICE], 0.0, atol=1e-6)
        # Right hand sat 0.2 right of center = one shoulder width -> x == 1.0.
        np.testing.assert_allclose(out[RIGHT_SLICE][:, 0], 1.0, atol=1e-5)
        np.testing.assert_allclose(out[RIGHT_SLICE][:, 1], 0.0, atol=1e-5)

    def test_missing_hand_zero_masked(self) -> None:
        out = FrameNormalizer()(make_frame(left=False))
        assert out is not None
        assert np.all(out[LEFT_SLICE] == 0.0)
        assert np.any(out[RIGHT_SLICE] != 0.0)

    def test_no_pose_ever_returns_none(self) -> None:
        assert FrameNormalizer()(make_frame(pose=False)) is None

    def test_reuses_last_valid_scale(self) -> None:
        norm = FrameNormalizer()
        assert norm(make_frame()) is not None
        out = norm(make_frame(pose=False))  # pose lost, hands still normalized
        assert out is not None
        np.testing.assert_allclose(out[RIGHT_SLICE][:, 0], 1.0, atol=1e-5)


class TestResample:
    @pytest.mark.parametrize("t,length", [(10, 32), (100, 32), (32, 32), (5, 48)])
    def test_output_length(self, t: int, length: int) -> None:
        seq = np.random.default_rng(0).random((t, NUM_LANDMARKS, 2)).astype(np.float32)
        assert resample_sequence(seq, length).shape == (length, NUM_LANDMARKS, 2)

    def test_endpoints_preserved(self) -> None:
        seq = np.random.default_rng(0).random((10, NUM_LANDMARKS, 2)).astype(np.float32)
        out = resample_sequence(seq, 32)
        np.testing.assert_allclose(out[0], seq[0], atol=1e-6)
        np.testing.assert_allclose(out[-1], seq[-1], atol=1e-6)

    def test_single_frame_repeats(self) -> None:
        seq = np.ones((1, NUM_LANDMARKS, 2), dtype=np.float32)
        out = resample_sequence(seq, 8)
        assert out.shape[0] == 8
        np.testing.assert_allclose(out, 1.0)


class TestQualityGate:
    def test_no_frames(self) -> None:
        assert quality_gate(0, 0, 0) == "no_readable_frames"

    def test_no_hands_at_all(self) -> None:
        assert quality_gate(100, 0, 0) == "no_hands_detected"

    def test_low_hand_ratio_rejected(self) -> None:
        assert quality_gate(100, 39, 39) is not None
        assert "hand_ratio" in quality_gate(100, 39, 39)

    def test_exactly_40_percent_passes(self) -> None:
        assert quality_gate(100, 40, 40) is None

    def test_too_few_valid_frames_rejected(self) -> None:
        reason = quality_gate(100, 50, 7)
        assert reason is not None and "valid_frames" in reason

    def test_eight_valid_frames_pass(self) -> None:
        assert quality_gate(100, 50, 8) is None

    def test_ratio_uses_active_span_not_total(self) -> None:
        # ASL Citizen: long idle lead-in/out, dense detection while signing.
        # 33 hand frames of 103 total but inside a 43-frame active span: PASS.
        assert quality_gate(103, 33, 33, active_span=43) is None

    def test_sparse_detection_within_span_still_rejected(self) -> None:
        # hands flicker in/out across the whole clip: 30/100 in-span -> reject
        reason = quality_gate(100, 30, 30, active_span=100)
        assert reason is not None and "hand_ratio" in reason
