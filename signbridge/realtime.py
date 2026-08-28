"""Real-time inference: webcam -> keypoints -> gloss stream -> utterances.

Architecture (each piece unit-testable without a camera):

  MotionGate          hysteresis state machine: are the hands moving (SIGNING)
                      or resting (IDLE)? While IDLE nothing is emitted.
  EmissionLogic       turns per-window classifier outputs into GlossEvents:
                      top-1 calibrated confidence must clear the threshold for
                      K consecutive windows, the gate must be SIGNING, and
                      repeats are suppressed.
  UtteranceSegmenter  collects GlossEvents; a 1.2 s pause ends the utterance.
  RealtimeRecognizer  the webcam loop wiring it all together with MediaPipe
                      and the exported TorchScript model.

All thresholds come from config/inference.yaml.
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import RUNS_DIR
from .events import GlossEvent
from .keypoints import FEATURE_DIM, LEFT_SLICE, RIGHT_SLICE, FrameNormalizer, resample_sequence

IDLE = "IDLE"
SIGNING = "SIGNING"


def hand_motion_energy(prev: np.ndarray | None, curr: np.ndarray) -> float:
    """Mean displacement of hand keypoints between two frames (normalized units).

    Only landmarks present (non-zero) in BOTH frames count; frames with no
    detected hands — or no previous frame — have zero energy by definition.
    """
    if prev is None:
        return 0.0
    hands_prev = np.concatenate([prev[LEFT_SLICE], prev[RIGHT_SLICE]])
    hands_curr = np.concatenate([curr[LEFT_SLICE], curr[RIGHT_SLICE]])
    present = np.any(hands_prev != 0.0, axis=1) & np.any(hands_curr != 0.0, axis=1)
    if not present.any():
        return 0.0
    disp = np.linalg.norm(hands_curr[present] - hands_prev[present], axis=1)
    return float(disp.mean())


class MotionGate:
    """Hysteresis gate over motion energy.

    Enter SIGNING when energy rises above `start_threshold`. Return to IDLE
    only after energy stays below `stop_threshold` for `n_idle_frames`
    consecutive frames — the two thresholds (hysteresis) prevent flickering
    when energy hovers near a single cutoff.
    """

    def __init__(self, start_threshold: float, stop_threshold: float,
                 n_idle_frames: int) -> None:
        self.start_threshold = start_threshold
        self.stop_threshold = stop_threshold
        self.n_idle_frames = n_idle_frames
        self.state = IDLE
        self._idle_count = 0

    def update(self, energy: float) -> str:
        if self.state == IDLE:
            if energy > self.start_threshold:
                self.state = SIGNING
                self._idle_count = 0
        else:
            if energy < self.stop_threshold:
                self._idle_count += 1
                if self._idle_count >= self.n_idle_frames:
                    self.state = IDLE
                    self._idle_count = 0
            else:
                self._idle_count = 0
        return self.state


class EmissionLogic:
    """Classifier windows -> emitted GlossEvents (see module docstring)."""

    def __init__(self, confidence_threshold: float, consecutive_windows: int,
                 suppress_repeat_s: float) -> None:
        self.confidence_threshold = confidence_threshold
        self.consecutive_windows = consecutive_windows
        self.suppress_repeat_s = suppress_repeat_s
        self._streak_gloss: str | None = None
        self._streak = 0
        self._last_emit_gloss: str | None = None
        self._last_emit_t = -1e9

    def update(self, top3: list[tuple[str, float]], signing: bool,
               t: float) -> GlossEvent | None:
        """Feed one classification window; returns a GlossEvent when one fires."""
        if not signing or not top3:
            # IDLE resets the streak: confidence built up before a pause
            # shouldn't carry over into the next signing burst.
            self._streak_gloss, self._streak = None, 0
            return None
        gloss, conf = top3[0]
        if conf < self.confidence_threshold:
            self._streak_gloss, self._streak = None, 0
            return None
        if gloss == self._streak_gloss:
            self._streak += 1
        else:
            self._streak_gloss, self._streak = gloss, 1
        if self._streak < self.consecutive_windows:
            return None
        # Suppress immediate repeats of the same gloss (holding a sign a beat
        # too long must not emit it twice).
        if gloss == self._last_emit_gloss and (t - self._last_emit_t) < self.suppress_repeat_s:
            return None
        self._last_emit_gloss, self._last_emit_t = gloss, t
        self._streak = 0  # a fresh emission needs a fresh streak
        return GlossEvent(gloss=gloss, confidence=conf, top3=list(top3), t=t)


class UtteranceSegmenter:
    """Groups GlossEvents into utterances, ended by `end_silence_s` of quiet."""

    def __init__(self, end_silence_s: float) -> None:
        self.end_silence_s = end_silence_s
        self._events: list[GlossEvent] = []
        self._last_t: float | None = None

    def add(self, event: GlossEvent) -> None:
        self._events.append(event)
        self._last_t = event.t

    def poll(self, now: float) -> list[GlossEvent] | None:
        """Call regularly; returns the finished utterance when the pause is long
        enough, else None."""
        if self._events and self._last_t is not None and (
            now - self._last_t >= self.end_silence_s
        ):
            finished, self._events, self._last_t = self._events, [], None
            return finished
        return None

    def flush(self) -> list[GlossEvent] | None:
        """Force-finish (e.g. on quit)."""
        if self._events:
            finished, self._events, self._last_t = self._events, [], None
            return finished
        return None


# ---------------------------------------------------------------------------
# Model + camera plumbing
# ---------------------------------------------------------------------------


@dataclass
class LoadedModel:
    predict: Callable[[np.ndarray], np.ndarray]  # (T,51,2) -> (C,) calibrated probs
    vocab: list[str]
    sequence_length: int
    device: str


def resolve_export(configured: str | Path) -> Path:
    """Resolve the model export path ('auto' = newest runs/*/export/model_ts.pt)."""
    if str(configured) != "auto":
        p = Path(configured)
        if not p.exists():
            raise FileNotFoundError(f"Configured model checkpoint not found: {p}")
        return p
    candidates = sorted(RUNS_DIR.glob("*/export/model_ts.pt"))
    if not candidates:
        raise FileNotFoundError(
            "No exported model found (runs/*/export/model_ts.pt). Run train.py "
            "then scripts\\export_model.py, or set model.checkpoint in "
            "config/inference.yaml."
        )
    return candidates[-1]


def demo_mask(cfg: dict[str, Any], vocab: list[str]) -> np.ndarray | None:
    """Boolean keep-mask over the model's classes for demo mode, or None.

    Demo mode limits recognition to the glosses in demo_vocab.yaml: probability
    mass outside the subset is zeroed and the rest renormalized (equivalent to
    masking logits before softmax). Demo words missing from the model's
    vocabulary are reported loudly and skipped.
    """
    demo_cfg = cfg.get("demo") or {}
    if not demo_cfg.get("enabled", False):
        return None
    import yaml

    from .config import REPO_ROOT

    with (REPO_ROOT / str(demo_cfg["vocab"])).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    words = [str(w).strip().upper() for w in raw["demo_vocab"]]
    index_of = {g: i for i, g in enumerate(vocab)}
    unknown = [w for w in words if w not in index_of]
    if unknown:
        print(f"[WARN] demo_vocab words not in the model vocabulary (ignored): {unknown}")
    keep = [index_of[w] for w in words if w in index_of]
    if not keep:
        raise ValueError("demo mode enabled but no demo_vocab word is in the model vocabulary")
    mask = np.zeros(len(vocab), dtype=bool)
    mask[keep] = True
    print(f"Demo mode: recognition restricted to {int(mask.sum())} glosses")
    return mask


def load_model(cfg: dict[str, Any]) -> LoadedModel:
    """Load the TorchScript export; GPU when available and allowed, else CPU."""
    import torch

    ts_path = resolve_export(cfg["model"]["checkpoint"])
    with (ts_path.parent / "export.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    device_cfg = str(cfg["model"]["device"])
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if device_cfg == "auto" else device_cfg
    )
    model = torch.jit.load(str(ts_path), map_location=device).eval()
    seq_len = int(meta["sequence_length"])
    vocab = list(meta["vocab"])
    mask = demo_mask(cfg, vocab)

    @torch.no_grad()
    def predict(window: np.ndarray) -> np.ndarray:
        seq = resample_sequence(window, seq_len).reshape(1, seq_len, FEATURE_DIM)
        x = torch.from_numpy(seq).to(device)
        probs = model(x)[0].cpu().numpy()
        if mask is not None:
            probs = np.where(mask, probs, 0.0)
            probs = probs / max(probs.sum(), 1e-9)
        return probs

    return LoadedModel(predict=predict, vocab=vocab,
                       sequence_length=seq_len, device=device)


def open_camera(index: int, width: int, height: int):
    """Open the webcam, falling back to DirectShow (Windows) with clear errors."""
    import cv2

    cap = cv2.VideoCapture(index)
    if not cap.isOpened() or not cap.read()[0]:
        cap.release()
        # The default MSMF backend often fails on Windows laptops; DirectShow
        # is the reliable fallback.
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened() or not cap.read()[0]:
        cap.release()
        raise RuntimeError(
            "Cannot read from the webcam. Common causes on Windows:\n"
            "  - another app (Zoom/Teams/browser) is using the camera — close it;\n"
            "  - camera access is blocked: Settings > Privacy & security > Camera\n"
            "    > 'Let desktop apps access your camera' must be ON;\n"
            "  - wrong camera index: try camera.index 1 in config/inference.yaml."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


class RealtimeRecognizer:
    """The live loop: webcam -> MediaPipe -> rolling window -> events.

    Callbacks:
      on_gloss(event: GlossEvent)            fired per recognized sign
      on_utterance(events: list[GlossEvent]) fired when a pause ends an utterance
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        on_gloss: Callable[[GlossEvent], None],
        on_utterance: Callable[[list[GlossEvent]], None],
        show_window: bool = True,
    ) -> None:
        self.cfg = cfg
        self.on_gloss = on_gloss
        self.on_utterance = on_utterance
        self.show_window = show_window
        self.model = load_model(cfg)
        g = cfg["motion_gate"]
        self.gate = MotionGate(float(g["start_threshold"]),
                               float(g["stop_threshold"]), int(g["n_idle_frames"]))
        e = cfg["emission"]
        self.emitter = EmissionLogic(float(e["confidence_threshold"]),
                                     int(e["consecutive_windows"]),
                                     float(e["suppress_repeat_s"]))
        self.segmenter = UtteranceSegmenter(float(cfg["utterance"]["end_silence_s"]))
        self.stride = int(cfg["window"]["classification_stride"])

    def top3(self, probs: np.ndarray) -> list[tuple[str, float]]:
        idx = np.argsort(-probs)[:3]
        return [(self.model.vocab[i], float(probs[i])) for i in idx]

    def run(self) -> None:
        """Blocking loop; press Q in the preview window (or Ctrl+C) to stop."""
        import cv2

        from .keypoints import create_holistic, process_frame_bgr

        cam = self.cfg["camera"]
        cap = open_camera(int(cam["index"]), int(cam["width"]), int(cam["height"]))
        holistic = create_holistic()
        normalizer = FrameNormalizer()
        window: deque[np.ndarray] = deque(maxlen=self.model.sequence_length)
        prev_frame: np.ndarray | None = None
        frame_i = 0
        # Rolling FPS of the full pipeline (capture + MediaPipe). If this is
        # well below the camera's native rate, MediaPipe is the bottleneck and
        # the buffer spans more wall-clock time than intended.
        frame_times: deque[float] = deque(maxlen=30)
        last_fps_print = time.monotonic()
        fps = 0.0
        print(f"Realtime recognition on {self.model.device} "
              f"({len(self.model.vocab)} glosses). Q quits.")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[WARN] Camera frame read failed — stopping.")
                    break
                now = time.monotonic()
                frame_times.append(now)
                if len(frame_times) >= 2:
                    fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                if now - last_fps_print >= 5.0:
                    span = self.model.sequence_length / fps if fps > 0 else 0.0
                    print(f"  [fps] pipeline {fps:4.1f} fps | "
                          f"{self.model.sequence_length}-frame window spans {span:.1f}s")
                    last_fps_print = now
                fr = process_frame_bgr(holistic, frame)
                norm = normalizer(fr)
                state = self.gate.update(
                    hand_motion_energy(prev_frame, norm) if norm is not None else 0.0
                )
                if norm is not None:
                    prev_frame = norm
                    window.append(norm)
                frame_i += 1

                if len(window) == window.maxlen and frame_i % self.stride == 0:
                    probs = self.model.predict(np.stack(window))
                    event = self.emitter.update(self.top3(probs), state == SIGNING, now)
                    if event is not None:
                        self.segmenter.add(event)
                        self.on_gloss(event)

                finished = self.segmenter.poll(now)
                if finished:
                    self.on_utterance(finished)

                if self.show_window:
                    cv2.putText(frame, f"{state}  {fps:.0f} fps", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 0) if state == SIGNING else (128, 128, 128), 2)
                    cv2.imshow("signbridge", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            pass
        finally:
            leftover = self.segmenter.flush()
            if leftover:
                self.on_utterance(leftover)
            cap.release()
            holistic.close()
            if self.show_window:
                cv2.destroyAllWindows()

