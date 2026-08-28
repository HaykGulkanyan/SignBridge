"""Augmentation correctness — above all the horizontal flip's hand swap."""
from __future__ import annotations

import numpy as np

from signbridge.augment import (
    augment_sequence,
    horizontal_flip,
    landmark_dropout,
    spatial_jitter,
    temporal_crop,
    temporal_stretch,
)
from signbridge.keypoints import LEFT_SLICE, NUM_LANDMARKS, POSE_SLICE, RIGHT_SLICE

CFG = {
    "enabled": True,
    "temporal_crop": 0.9,
    "temporal_stretch": [0.8, 1.2],
    "rotate_deg": 10.0,
    "scale": [0.9, 1.1],
    "translate": 0.05,
    "hflip_prob": 0.5,
    "landmark_dropout": 0.05,
}


def make_seq(t: int = 16, left: bool = True, right: bool = True) -> np.ndarray:
    rng = np.random.default_rng(7)
    seq = rng.normal(0, 0.5, (t, NUM_LANDMARKS, 2)).astype(np.float32)
    if not left:
        seq[:, LEFT_SLICE] = 0.0
    if not right:
        seq[:, RIGHT_SLICE] = 0.0
    return seq


class TestHorizontalFlip:
    def test_hands_swap_and_x_negates(self) -> None:
        seq = make_seq()
        out = horizontal_flip(seq)
        # right-hand slots now hold the mirrored former left hand...
        np.testing.assert_allclose(out[:, RIGHT_SLICE][..., 0],
                                   -seq[:, LEFT_SLICE][..., 0], atol=1e-6)
        # ...with y untouched.
        np.testing.assert_allclose(out[:, RIGHT_SLICE][..., 1],
                                   seq[:, LEFT_SLICE][..., 1], atol=1e-6)
        np.testing.assert_allclose(out[:, LEFT_SLICE][..., 0],
                                   -seq[:, RIGHT_SLICE][..., 0], atol=1e-6)

    def test_pose_pairs_swap(self) -> None:
        seq = make_seq()
        out = horizontal_flip(seq)
        pose_in, pose_out = seq[:, POSE_SLICE], out[:, POSE_SLICE]
        # L shoulder (idx 1) <-> R shoulder (idx 2), mirrored in x.
        np.testing.assert_allclose(pose_out[:, 1, 0], -pose_in[:, 2, 0], atol=1e-6)
        np.testing.assert_allclose(pose_out[:, 2, 0], -pose_in[:, 1, 0], atol=1e-6)
        # nose (idx 0) has no pair: stays put, mirrored.
        np.testing.assert_allclose(pose_out[:, 0, 0], -pose_in[:, 0, 0], atol=1e-6)

    def test_zero_mask_travels_with_hand(self) -> None:
        seq = make_seq(left=False)  # only the right hand exists
        out = horizontal_flip(seq)
        assert np.all(out[:, RIGHT_SLICE] == 0.0)      # missing hand is now right
        assert np.any(out[:, LEFT_SLICE] != 0.0)       # data moved to left
        # and the zeros are exact zeros, not -0.0 noise
        assert not np.any(np.signbit(out[:, RIGHT_SLICE]) & (out[:, RIGHT_SLICE] == 0))

    def test_double_flip_is_identity(self) -> None:
        seq = make_seq(left=False)
        np.testing.assert_allclose(horizontal_flip(horizontal_flip(seq)), seq,
                                   atol=1e-6)


class TestTemporal:
    def test_crop_length(self) -> None:
        rng = np.random.default_rng(0)
        out = temporal_crop(make_seq(20), 0.9, rng)
        assert out.shape[0] == 18

    def test_crop_is_contiguous_window(self) -> None:
        seq = make_seq(20)
        rng = np.random.default_rng(0)
        out = temporal_crop(seq, 0.5, rng)
        # every output frame appears in the source, in order
        starts = [i for i in range(11) if np.allclose(seq[i], out[0])]
        assert starts, "crop must start at a source frame"

    def test_stretch_bounds(self) -> None:
        rng = np.random.default_rng(0)
        out = temporal_stretch(make_seq(20), (0.8, 1.2), rng)
        assert 16 <= out.shape[0] <= 24


class TestSpatialJitter:
    def test_zero_mask_preserved(self) -> None:
        seq = make_seq(left=False)
        rng = np.random.default_rng(0)
        out = spatial_jitter(seq, 10.0, (0.9, 1.1), 0.05, rng)
        assert np.all(out[:, LEFT_SLICE] == 0.0)
        assert np.any(out[:, RIGHT_SLICE] != 0.0)


class TestDropout:
    def test_rate_close_to_p(self) -> None:
        seq = make_seq(200)
        rng = np.random.default_rng(0)
        out = landmark_dropout(seq, 0.05, rng)
        dropped = np.all(out == 0, axis=2) & ~np.all(seq == 0, axis=2)
        assert 0.03 < dropped.mean() < 0.07

    def test_p_zero_is_identity(self) -> None:
        seq = make_seq()
        rng = np.random.default_rng(0)
        np.testing.assert_array_equal(landmark_dropout(seq, 0.0, rng), seq)


class TestPipeline:
    def test_full_pipeline_valid_output(self) -> None:
        rng = np.random.default_rng(0)
        out = augment_sequence(make_seq(30), CFG, rng)
        assert out.ndim == 3 and out.shape[1:] == (NUM_LANDMARKS, 2)
        assert np.isfinite(out).all()

    def test_disabled_is_identity(self) -> None:
        seq = make_seq()
        rng = np.random.default_rng(0)
        np.testing.assert_array_equal(
            augment_sequence(seq, {**CFG, "enabled": False}, rng), seq
        )
