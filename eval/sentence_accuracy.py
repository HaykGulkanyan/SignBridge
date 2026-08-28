"""Sentence-level accuracy: the metric that matters.

    python eval\\sentence_accuracy.py                       # stream mode (default)
    python eval\\sentence_accuracy.py --mode per-clip       # isolate vision+LLM
    python eval\\sentence_accuracy.py --run runs\\20260723-1200

Builds 40 scripted utterances (3-6 glosses each) from TEST-SPLIT videos
concatenated per utterance, runs them through the recognition pipeline and the
LLM module, and scores each sentence two ways:

  1. exact-gloss-recovery: the LLM's resolved_glosses equal the intended
     gloss sequence exactly;
  2. semantic match: a GPT-4o-mini judge decides whether the English sentence
     preserves the intended meaning.

Target: >= 90% sentence-level accuracy. Both scores are reported; misses are
reported honestly with the gap and concrete recommendations.

Modes:
  stream    (default) concatenate the clips' keypoints and push them through
            the SAME sliding-window + motion-gate + emission logic as realtime
            — segmentation errors count against the score.
  per-clip  classify each clip separately (one position per clip) — isolates
            vision+LLM errors from segmentation.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signbridge.config import REPO_ROOT, REPORTS_DIR, load_inference_config
from signbridge.events import GlossEvent
from signbridge.llm import SentenceGenerator
from signbridge.realtime import (
    SIGNING,
    EmissionLogic,
    LoadedModel,
    MotionGate,
    hand_motion_energy,
    load_model,
)

TARGET = 0.90
SEED = 42

# 40 scripted utterances, 3-6 glosses each, using commonly-covered vocabulary.
TEMPLATES: list[list[str]] = [
    ["ME", "GO", "MEETING", "TOMORROW"],
    ["YOU", "NEED", "HELP"],
    ["WE", "DISCUSS", "PROJECT", "TODAY"],
    ["ME", "UNDERSTAND", "NO"],
    ["PLEASE", "SLOW", "AGAIN"],
    ["MEETING", "START", "NOW"],
    ["ME", "BUSY", "TODAY", "SORRY"],
    ["YOU", "WANT", "DRINK", "WATER"],
    ["ME", "TIRED", "NEED", "REST"],
    ["WORK", "FINISH", "TOMORROW", "MORNING"],
    ["ME", "HAPPY", "MEET", "YOU"],
    ["PROBLEM", "HARD", "NEED", "HELP"],
    ["WE", "TALK", "PHONE", "TOMORROW"],
    ["YOU", "READ", "DOCUMENT", "NOW"],
    ["ME", "WRITE", "EMAIL", "TODAY"],
    ["TEAM", "MEETING", "MORNING", "IMPORTANT"],
    ["ME", "KNOW", "ANSWER", "YES"],
    ["CHANGE", "PLAN", "NOW", "IMPORTANT"],
    ["ME", "GO", "HOME", "NIGHT"],
    ["DOCTOR", "HELP", "ME", "TODAY"],
    ["ME", "WANT", "LEARN", "MORE"],
    ["WE", "START", "PROJECT", "NEXT", "WEEK"],
    ["YOU", "COME", "OFFICE", "TOMORROW"],
    ["ME", "SICK", "STAY", "HOME"],
    ["TIME", "MEETING", "CHANGE", "AGAIN"],
    ["ME", "TRY", "FIND", "SOLUTION", "NOW"],
    ["GOOD", "IDEA", "THANK-YOU"],
    ["WE", "NEED", "MORE", "TIME", "PLEASE"],
    ["YOU", "TEACH", "ME", "TOMORROW"],
    ["ME", "BUY", "CAR", "NEXT", "MONTH"],
    ["FAMILY", "COME", "HOME", "WEEK"],
    ["WORK", "HARD", "RESULT", "GOOD"],
    ["ME", "WAIT", "YOU", "OFFICE"],
    ["WATER", "DRINK", "IMPORTANT", "DAY"],
    ["YOU", "CHECK", "COMPUTER", "PLEASE"],
    ["ME", "SEND", "FILE", "NOW"],
    ["MONEY", "PROBLEM", "WE", "DISCUSS"],
    ["ME", "LIKE", "WORK", "TEAM"],
    ["HELP", "ME", "OPEN", "DOCUMENT"],
    ["WE", "FINISH", "GOOD", "WORK", "TODAY"],
]

JUDGE_SYSTEM = """You judge whether an English sentence preserves the meaning of
an intended ASL gloss sequence. The sentence may reorder words, add function
words, and conjugate — that is correct English rendering, not an error. It fails
only if it drops, adds, or changes MEANING (wrong subject, wrong action, wrong
object, wrong time, negation flipped...). Respond with strict JSON:
{"match": true|false, "reason": "..."}"""


def build_utterances(
    index: pd.DataFrame, rng: random.Random
) -> list[dict[str, Any]]:
    """Instantiate the 40 templates with concrete test-split clips."""
    by_gloss: dict[str, list[str]] = {
        g: sub["npy"].tolist()
        for g, sub in index[index["split"] == "test"].groupby("target")
    }
    covered = sorted(by_gloss)
    if not covered:
        raise SystemExit("[FAIL] No test-split keypoints found — extract first.")
    utterances = []
    for template in TEMPLATES:
        glosses, substitutions = [], {}
        for g in template:
            if g in by_gloss:
                glosses.append(g)
            else:  # keep 40 utterances even if coverage changes
                repl = rng.choice(covered)
                substitutions[g] = repl
                glosses.append(repl)
        clips = [rng.choice(by_gloss[g]) for g in glosses]
        utterances.append({"glosses": glosses, "clips": clips,
                           "substitutions": substitutions})
    return utterances


def positions_per_clip(model: LoadedModel, clip_arrays: list[np.ndarray]
                       ) -> list[list[tuple[str, float]]]:
    """One position per clip: classify each clip independently."""
    out = []
    for arr in clip_arrays:
        probs = model.predict(arr)
        idx = np.argsort(-probs)[:3]
        out.append([(model.vocab[i], float(probs[i])) for i in idx])
    return out


def positions_stream(model: LoadedModel, clip_arrays: list[np.ndarray],
                     inf_cfg: dict[str, Any]) -> list[list[tuple[str, float]]]:
    """Concatenate clips and run the realtime window/gate/emission machinery."""
    g = inf_cfg["motion_gate"]
    gate = MotionGate(float(g["start_threshold"]), float(g["stop_threshold"]),
                      int(g["n_idle_frames"]))
    e = inf_cfg["emission"]
    emitter = EmissionLogic(float(e["confidence_threshold"]),
                            int(e["consecutive_windows"]),
                            float(e["suppress_repeat_s"]))
    stride = int(inf_cfg["window"]["classification_stride"])
    stream = np.concatenate(clip_arrays, axis=0)
    seq_len = model.sequence_length
    fps = 30.0  # ASL Citizen clips are ~30 fps; time only drives repeat suppression
    positions = []
    prev = None
    window: list[np.ndarray] = []
    for i, frame in enumerate(stream):
        state = gate.update(hand_motion_energy(prev, frame))
        prev = frame
        window.append(frame)
        if len(window) > seq_len:
            window.pop(0)
        if len(window) == seq_len and i % stride == 0:
            probs = model.predict(np.stack(window))
            idx = np.argsort(-probs)[:3]
            top3 = [(model.vocab[j], float(probs[j])) for j in idx]
            event = emitter.update(top3, state == SIGNING, t=i / fps)
            if event is not None:
                positions.append(list(event.top3))
    return positions


def judge_semantic(generator: SentenceGenerator, intended: list[str],
                   sentence: str) -> tuple[bool, str]:
    """GPT-4o-mini judge; on failure, fall back to exact-recovery semantics."""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content":
            f"Intended gloss sequence: {' '.join(intended)}\n"
            f"Sentence: {sentence}"},
    ]
    try:
        raw = generator._request(messages)
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        return bool(obj["match"]), str(obj.get("reason", ""))
    except Exception as exc:
        return False, f"judge failed: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stream", "per-clip"), default="stream")
    parser.add_argument("--config", type=Path, default=None,
                        help="alternate inference.yaml")
    args = parser.parse_args()

    import os

    if not os.environ.get("OPENAI_API_KEY"):
        print("[FAIL] OPENAI_API_KEY is not set — the LLM module and the judge "
              "need it. Set it with: $env:OPENAI_API_KEY = 'sk-...'")
        return 1

    inf_cfg = load_inference_config(args.config)
    model = load_model(inf_cfg)
    generator = SentenceGenerator(inf_cfg, REPO_ROOT)

    # Locate the keypoints index the exported model was trained against.
    from signbridge.data import resolve_keypoints_dir

    kp_dir = resolve_keypoints_dir("auto")
    index = pd.read_csv(kp_dir / "index.csv", dtype=str, keep_default_na=False)
    rng = random.Random(SEED)
    utterances = build_utterances(index, rng)
    print(f"Evaluating {len(utterances)} scripted utterances "
          f"(mode={args.mode}, model on {model.device})")

    results = []
    exact_ok = 0
    semantic_ok = 0
    for i, utt in enumerate(utterances, start=1):
        arrays = [np.load(kp_dir / npy) for npy in utt["clips"]]
        if args.mode == "per-clip":
            positions = positions_per_clip(model, arrays)
        else:
            positions = positions_stream(model, arrays, inf_cfg)
        if not positions:
            results.append({**utt, "positions": [], "sentence": "",
                            "resolved_glosses": [], "exact": False,
                            "semantic": False, "note": "no emissions"})
            print(f"  {i:2d}. {' '.join(utt['glosses'])}: NO EMISSIONS")
            continue
        events = [GlossEvent(gloss=p[0][0], confidence=p[0][1], top3=p,
                             t=float(j)) for j, p in enumerate(positions)]
        utterance = generator.resolve_utterance(events)
        exact = utterance.resolved_glosses == utt["glosses"]
        semantic, reason = judge_semantic(generator, utt["glosses"],
                                          utterance.sentence)
        exact_ok += exact
        semantic_ok += semantic
        results.append({
            "intended": utt["glosses"], "substitutions": utt["substitutions"],
            "emitted_positions": positions,
            "resolved_glosses": utterance.resolved_glosses,
            "sentence": utterance.sentence,
            "exact": exact, "semantic": semantic, "judge_reason": reason,
        })
        mark = "OK " if semantic else "MISS"
        print(f"  {i:2d}. [{mark}] {' '.join(utt['glosses'])} -> "
              f"\"{utterance.sentence}\"")
        time.sleep(0.2)  # gentle pacing for the API

    n = len(utterances)
    exact_acc, semantic_acc = exact_ok / n, semantic_ok / n
    print()
    print("=" * 66)
    print(f"SENTENCE-LEVEL ACCURACY ({args.mode} mode, {n} utterances)")
    print(f"  exact-gloss-recovery: {exact_acc:.0%}")
    print(f"  semantic match:       {semantic_acc:.0%}   (target >= {TARGET:.0%})")
    print("=" * 66)
    if semantic_acc < TARGET:
        gap = TARGET - semantic_acc
        print(f"TARGET MISSED by {gap:.0%}. Concrete recommendations:")
        print("  - Run --mode per-clip: if it scores much higher, the loss is in")
        print("    emission/segmentation — tune motion_gate thresholds and")
        print("    consecutive_windows in config/inference.yaml.")
        print("  - If per-clip also misses: improve the classifier (see the")
        print("    recommendations printed by scripts\\evaluate.py) or add few-shot")
        print("    examples in signbridge/llm.py covering the observed error types.")
        print("  - Check reports/sentence_accuracy.json for per-utterance failures;")
        print("    prune or re-record systematically-failing glosses.")
    else:
        print("Sentence-level target met.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "sentence_accuracy.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "n": n, "exact_gloss_recovery": exact_acc,
                   "semantic_match": semantic_acc, "target": TARGET,
                   "results": results}, f, indent=2)
    print(f"Full results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
