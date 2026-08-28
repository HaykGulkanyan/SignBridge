"""SignBridge command-line interface.

    signbridge run                # live recognition, LLM sentences
    signbridge run --no-llm       # offline: sentences = joined top-1 glosses
    signbridge run --speak        # also voice sentences with offline TTS (pyttsx3)

(equivalently: python -m signbridge.cli run ...)
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
from pathlib import Path

from .config import REPO_ROOT, load_inference_config
from .events import GlossEvent


class Speaker:
    """Offline TTS in a background thread so speech never stalls recognition."""

    def __init__(self, rate: int) -> None:
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._rate = rate
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", self._rate)
        while True:
            text = self._queue.get()
            if text is None:
                return
            engine.say(text)
            engine.runAndWait()

    def say(self, text: str) -> None:
        self._queue.put(text)

    def close(self) -> None:
        self._queue.put(None)


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_inference_config(args.config)
    if args.camera is not None:
        cfg["camera"]["index"] = args.camera

    if args.no_llm or not cfg["llm"]["enabled"]:
        from .llm import NoLLM

        generator = NoLLM()
        print("LLM disabled — sentences are joined top-1 glosses.")
    else:
        import os

        if not os.environ.get("OPENAI_API_KEY"):
            print("[FAIL] OPENAI_API_KEY is not set. Either set it "
                  "($env:OPENAI_API_KEY = 'sk-...') or use --no-llm.")
            return 1
        from .llm import SentenceGenerator

        generator = SentenceGenerator(cfg, REPO_ROOT)

    speaker = Speaker(int(cfg["tts"]["rate"])) if args.speak else None

    def on_gloss(event: GlossEvent) -> None:
        top3 = "  ".join(f"{g} {c:.2f}" for g, c in event.top3)
        print(f"  [{event.t:8.1f}s] {event.gloss:<15s} ({top3})")

    def on_utterance(events: list[GlossEvent]) -> None:
        utterance = generator.resolve_utterance(events)
        print(f"\n>>> {utterance.sentence}")
        if utterance.resolved_glosses != utterance.glosses:
            print(f"    (LLM corrected: {' '.join(utterance.glosses)} -> "
                  f"{' '.join(utterance.resolved_glosses)})")
        print()
        if speaker is not None:
            speaker.say(utterance.sentence)

    from .realtime import RealtimeRecognizer

    try:
        recognizer = RealtimeRecognizer(cfg, on_gloss, on_utterance,
                                        show_window=not args.no_window)
        recognizer.run()
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    finally:
        if speaker is not None:
            speaker.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="signbridge", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="live webcam sign recognition")
    run.add_argument("--config", type=Path, default=None,
                     help="alternate inference.yaml")
    run.add_argument("--camera", type=int, default=None, help="webcam index override")
    run.add_argument("--no-llm", action="store_true",
                     help="skip the LLM; output joined top-1 glosses")
    run.add_argument("--speak", action="store_true",
                     help="voice each sentence with offline TTS")
    run.add_argument("--no-window", action="store_true",
                     help="run without the camera preview window")
    run.set_defaults(func=cmd_run)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
