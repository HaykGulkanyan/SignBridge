"""Emission logic, motion-gate hysteresis, utterance segmentation, energy."""
from __future__ import annotations

import numpy as np
import pytest

from signbridge.events import GlossEvent
from signbridge.keypoints import LEFT_SLICE, NUM_LANDMARKS
from signbridge.realtime import (
    IDLE,
    SIGNING,
    EmissionLogic,
    MotionGate,
    UtteranceSegmenter,
    demo_mask,
    hand_motion_energy,
)

TOP3_HELLO = [("HELLO", 0.9), ("HI", 0.05), ("HELP", 0.02)]
TOP3_LOW = [("HELLO", 0.5), ("HI", 0.3), ("HELP", 0.1)]


def emitter(k: int = 2, threshold: float = 0.7, suppress: float = 1.0) -> EmissionLogic:
    return EmissionLogic(threshold, k, suppress)


class TestEmissionLogic:
    def test_needs_k_consecutive_windows(self) -> None:
        e = emitter(k=2)
        assert e.update(TOP3_HELLO, True, t=0.0) is None
        event = e.update(TOP3_HELLO, True, t=0.1)
        assert event is not None and event.gloss == "HELLO"
        assert event.top3 == TOP3_HELLO and event.confidence == 0.9

    def test_below_threshold_never_emits(self) -> None:
        e = emitter(k=2)
        for i in range(10):
            assert e.update(TOP3_LOW, True, t=i * 0.1) is None

    def test_threshold_break_resets_streak(self) -> None:
        e = emitter(k=2)
        assert e.update(TOP3_HELLO, True, 0.0) is None
        assert e.update(TOP3_LOW, True, 0.1) is None      # streak broken
        assert e.update(TOP3_HELLO, True, 0.2) is None    # restart at 1
        assert e.update(TOP3_HELLO, True, 0.3) is not None

    def test_gloss_change_resets_streak(self) -> None:
        e = emitter(k=2)
        other = [("YES", 0.9), ("NO", 0.05), ("MAYBE", 0.02)]
        assert e.update(TOP3_HELLO, True, 0.0) is None
        assert e.update(other, True, 0.1) is None         # different gloss: 1
        assert e.update(other, True, 0.2) is not None

    def test_idle_gate_blocks_and_resets(self) -> None:
        e = emitter(k=2)
        assert e.update(TOP3_HELLO, True, 0.0) is None
        assert e.update(TOP3_HELLO, False, 0.1) is None   # IDLE: no emission...
        assert e.update(TOP3_HELLO, True, 0.2) is None    # ...and streak restarted
        assert e.update(TOP3_HELLO, True, 0.3) is not None

    def test_repeat_suppression(self) -> None:
        e = emitter(k=1, suppress=1.0)
        assert e.update(TOP3_HELLO, True, 0.0) is not None
        assert e.update(TOP3_HELLO, True, 0.5) is None        # within window
        assert e.update(TOP3_HELLO, True, 1.5) is not None    # window elapsed

    def test_different_gloss_not_suppressed(self) -> None:
        e = emitter(k=1, suppress=1.0)
        other = [("YES", 0.9), ("NO", 0.05), ("MAYBE", 0.02)]
        assert e.update(TOP3_HELLO, True, 0.0) is not None
        assert e.update(other, True, 0.2) is not None


class TestMotionGate:
    def gate(self) -> MotionGate:
        return MotionGate(start_threshold=0.015, stop_threshold=0.008, n_idle_frames=3)

    def test_starts_idle(self) -> None:
        assert self.gate().state == IDLE

    def test_enters_signing_above_start(self) -> None:
        g = self.gate()
        assert g.update(0.02) == SIGNING

    def test_hysteresis_band_keeps_signing(self) -> None:
        g = self.gate()
        g.update(0.02)
        # 0.01 is below start but above stop: no state change, forever.
        for _ in range(10):
            assert g.update(0.01) == SIGNING

    def test_needs_n_idle_frames_below_stop(self) -> None:
        g = self.gate()
        g.update(0.02)
        assert g.update(0.005) == SIGNING
        assert g.update(0.005) == SIGNING
        assert g.update(0.005) == IDLE          # 3rd consecutive quiet frame

    def test_energy_spike_resets_idle_count(self) -> None:
        g = self.gate()
        g.update(0.02)
        g.update(0.005)
        g.update(0.005)
        g.update(0.01)                           # above stop: counter resets
        assert g.update(0.005) == SIGNING
        assert g.update(0.005) == SIGNING
        assert g.update(0.005) == IDLE

    def test_idle_stays_idle_below_start(self) -> None:
        g = self.gate()
        assert g.update(0.01) == IDLE            # above stop but below start


class TestUtteranceSegmenter:
    def event(self, t: float) -> GlossEvent:
        return GlossEvent("HELLO", 0.9, TOP3_HELLO, t)

    def test_pause_ends_utterance(self) -> None:
        s = UtteranceSegmenter(end_silence_s=1.2)
        s.add(self.event(0.0))
        s.add(self.event(0.5))
        assert s.poll(1.0) is None               # only 0.5 s since last event
        finished = s.poll(1.8)                   # 1.3 s of silence
        assert finished is not None and len(finished) == 2

    def test_empty_never_finishes(self) -> None:
        assert UtteranceSegmenter(1.2).poll(100.0) is None

    def test_poll_clears_buffer(self) -> None:
        s = UtteranceSegmenter(1.2)
        s.add(self.event(0.0))
        assert s.poll(2.0) is not None
        assert s.poll(4.0) is None

    def test_flush(self) -> None:
        s = UtteranceSegmenter(1.2)
        s.add(self.event(0.0))
        assert s.flush() == [self.event(0.0)]
        assert s.flush() is None


class TestDemoMask:
    def write_demo(self, tmp_path, words) -> dict:
        # demo_mask resolves the vocab path against REPO_ROOT, so patch a
        # relative path within tmp via monkeypatched REPO_ROOT-independent
        # absolute config instead: write into the real repo config? No —
        # point demo.vocab at an absolute path (str() keeps it usable).
        p = tmp_path / "demo.yaml"
        p.write_text(
            "demo_vocab:\n" + "".join(f"  - {w}\n" for w in words),
            encoding="utf-8",
        )
        return {"demo": {"enabled": True, "vocab": str(p)}}

    def test_disabled_returns_none(self) -> None:
        assert demo_mask({"demo": {"enabled": False}}, ["A", "B"]) is None
        assert demo_mask({}, ["A", "B"]) is None

    def test_mask_selects_demo_classes(self, tmp_path) -> None:
        cfg = self.write_demo(tmp_path, ["HELLO", "HELP"])
        mask = demo_mask(cfg, ["HELLO", "GOODBYE", "HELP"])
        assert mask is not None
        assert mask.tolist() == [True, False, True]

    def test_unknown_words_skipped(self, tmp_path) -> None:
        cfg = self.write_demo(tmp_path, ["HELLO", "UNICORN"])
        mask = demo_mask(cfg, ["HELLO", "GOODBYE"])
        assert mask.tolist() == [True, False]

    def test_all_unknown_raises(self, tmp_path) -> None:
        cfg = self.write_demo(tmp_path, ["UNICORN"])
        with pytest.raises(ValueError):
            demo_mask(cfg, ["HELLO"])


class TestMotionEnergy:
    def frame(self, x: float) -> np.ndarray:
        f = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
        f[LEFT_SLICE] = x, 0.5
        return f

    def test_no_previous_frame_is_zero(self) -> None:
        assert hand_motion_energy(None, self.frame(0.1)) == 0.0

    def test_no_hands_is_zero(self) -> None:
        empty = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
        assert hand_motion_energy(self.frame(0.1), empty) == 0.0

    def test_displacement_measured(self) -> None:
        e = hand_motion_energy(self.frame(0.1), self.frame(0.15))
        assert abs(e - 0.05) < 1e-6
