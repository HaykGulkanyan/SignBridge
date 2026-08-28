"""LLM correction & sentence module (GPT-4o-mini) — a core accuracy feature.

The classifier is imperfect but its top-3 usually contains the right gloss.
This module hands GPT-4o-mini the whole utterance — every position's top-3
candidates with calibrated confidences, the recent conversation, and the
classifier's known-confusable pairs — and asks it to (a) pick the most
plausible candidate per position, (b) render one natural English sentence, and
(c) answer in strict JSON with `resolved_glosses` + `sentence`, which makes its
corrections observable and testable (eval/sentence_accuracy.py).

Reliability: request timeout, exponential-backoff retries, one re-ask on
malformed JSON, then a deterministic fallback (join the top-1 glosses). Every
request/response lands in a local JSONL log.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from .events import GlossEvent, UtteranceEvent

Position = list[tuple[str, float]]  # one utterance position: [(gloss, conf) x3]

SYSTEM_PROMPT = """You convert American Sign Language gloss sequences into English.

The user sends an utterance as numbered positions. Each position lists up to 3
candidate glosses with confidences (0-1) from a sign classifier, best first.
The classifier makes mistakes; the true gloss is usually among the candidates.
You may also receive recent conversation sentences and a list of gloss pairs
the classifier often confuses.

Do exactly this:
(a) For each position choose the candidate that makes the sentence and the
    conversation most plausible, under these strict rules:
    - DEFAULT to the top-1 candidate. Confidences are calibrated: 0.9+ means
      almost certainly correct.
    - Override top-1 ONLY when it makes the sentence implausible AND a lower
      candidate fits clearly better, or the swap matches a known-confusable
      pair. A top-1 with confidence >= 0.9 may only be overridden if it is
      grammatically impossible in every reading of the sentence.
    - NEVER choose a candidate with confidence < 0.02.
    - Never override just to make the sentence flow more nicely; prefer an
      awkward-but-faithful reading over a fluent invention.
    - Choose only from the listed candidates — never invent a gloss.
(b) Render the chosen sequence as ONE natural, concise English sentence with
    correct grammar (ASL gloss order differs from English; reorder freely, add
    function words, conjugate). Questions get question marks.
(c) Respond with STRICT JSON, nothing else, exactly this shape:
    {"resolved_glosses": ["GLOSS", ...], "sentence": "..."}
    resolved_glosses has exactly one chosen gloss per input position, in order."""

# Five few-shot examples covering the required scenarios.
FEW_SHOT: list[tuple[str, str]] = [
    # 1. straightforward rendering
    (
        "Positions:\n"
        "1. ME (0.95) | MY (0.03) | YOU (0.01)\n"
        "2. GO (0.91) | COME (0.05) | MOVE (0.02)\n"
        "3. MEETING (0.88) | MORNING (0.07) | DISCUSS (0.03)\n"
        "4. TOMORROW (0.93) | TODAY (0.04) | YESTERDAY (0.01)",
        '{"resolved_glosses": ["ME", "GO", "MEETING", "TOMORROW"], '
        '"sentence": "I am going to the meeting tomorrow."}',
    ),
    # 2. top-2 correction: NICE edges out NEED on confidence but makes no sense
    (
        "Positions:\n"
        "1. YOU (0.90) | YOUR (0.06) | WE (0.02)\n"
        "2. NICE (0.48) | NEED (0.45) | NAME (0.04)\n"
        "3. HELP (0.86) | HELLO (0.08) | TELL (0.03)",
        '{"resolved_glosses": ["YOU", "NEED", "HELP"], '
        '"sentence": "Do you need help?"}',
    ),
    # 3. confusable-pair correction guided by the confusion list
    (
        "Known confusable pairs: NAME<->EMAIL\n"
        "Recent conversation:\n"
        "- I will send you the document.\n"
        "Positions:\n"
        "1. YOUR (0.89) | YOU (0.07) | OUR (0.02)\n"
        "2. NAME (0.58) | EMAIL (0.36) | MESSAGE (0.04)\n"
        "3. WHAT (0.92) | WHERE (0.04) | WHEN (0.02)",
        '{"resolved_glosses": ["YOUR", "EMAIL", "WHAT"], '
        '"sentence": "What is your email?"}',
    ),
    # 4. conversation context resolves an elliptical answer
    (
        "Recent conversation:\n"
        "- When is the deadline?\n"
        "Positions:\n"
        "1. TOMORROW (0.84) | TODAY (0.10) | TWO (0.03)\n"
        "2. MORNING (0.81) | MEETING (0.12) | MONTH (0.04)",
        '{"resolved_glosses": ["TOMORROW", "MORNING"], '
        '"sentence": "Tomorrow morning."}',
    ),
    # 5. single-gloss utterance
    (
        "Positions:\n"
        "1. THANK-YOU (0.96) | WELCOME (0.02) | GOOD (0.01)",
        '{"resolved_glosses": ["THANK-YOU"], "sentence": "Thank you."}',
    ),
]


def format_positions(positions: list[Position]) -> str:
    """Numbered candidate lines: '1. HELLO (0.92) | HELP (0.05) | HI (0.02)'."""
    lines = []
    for i, cands in enumerate(positions, start=1):
        lines.append(
            f"{i}. " + " | ".join(f"{g} ({c:.2f})" for g, c in cands)
        )
    return "\n".join(lines)


def relevant_confusions(
    confusions: list[dict[str, Any]], positions: list[Position]
) -> list[tuple[str, str]]:
    """Confusable pairs where at least one member appears among the candidates."""
    present = {g for pos in positions for g, _ in pos}
    out = []
    for entry in confusions:
        a, b = entry["pair"]
        if a in present or b in present:
            out.append((a, b))
    return out


def build_user_message(
    positions: list[Position],
    context_sentences: list[str],
    confusions: list[tuple[str, str]],
) -> str:
    """Assemble the final user message (unit-tested; no network involved)."""
    parts: list[str] = []
    if confusions:
        parts.append(
            "Known confusable pairs: "
            + ", ".join(f"{a}<->{b}" for a, b in confusions)
        )
    if context_sentences:
        parts.append(
            "Recent conversation:\n"
            + "\n".join(f"- {s}" for s in context_sentences)
        )
    parts.append("Positions:\n" + format_positions(positions))
    return "\n".join(parts)


def build_messages(
    positions: list[Position],
    context_sentences: list[str],
    confusions: list[tuple[str, str]],
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, assistant in FEW_SHOT:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    messages.append({
        "role": "user",
        "content": build_user_message(positions, context_sentences, confusions),
    })
    return messages


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_response(text: str, n_positions: int) -> tuple[list[str], str]:
    """Parse the model's JSON defensively; raise ValueError when unusable.

    Tolerates markdown code fences and surrounding prose; requires
    resolved_glosses to be exactly one uppercase-able string per position and
    sentence to be a non-empty string.
    """
    candidate = text.strip()
    fenced = _FENCE_RE.search(candidate)
    if fenced:
        candidate = fenced.group(1)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in response")
    try:
        obj = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    resolved = obj.get("resolved_glosses")
    sentence = obj.get("sentence")
    if not isinstance(resolved, list) or not all(isinstance(g, str) for g in resolved):
        raise ValueError("resolved_glosses must be a list of strings")
    if len(resolved) != n_positions:
        raise ValueError(
            f"resolved_glosses has {len(resolved)} entries for {n_positions} positions"
        )
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("sentence must be a non-empty string")
    return [g.strip().upper() for g in resolved], sentence.strip()


def fallback_result(positions: list[Position]) -> tuple[list[str], str]:
    """Deterministic no-LLM fallback: join the top-1 glosses."""
    top1 = [pos[0][0] for pos in positions if pos]
    return top1, " ".join(top1)


class SentenceGenerator:
    """Stateful gloss->sentence converter with context, retries, and logging."""

    def __init__(self, cfg: dict[str, Any], repo_root: Path) -> None:
        llm_cfg = cfg["llm"]
        self.model = str(llm_cfg["model"])
        self.timeout_s = float(llm_cfg["timeout_s"])
        self.max_retries = int(llm_cfg["max_retries"])
        self.context: deque[str] = deque(maxlen=int(llm_cfg["context_sentences"]))
        self.log_path = repo_root / str(llm_cfg["log_path"])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        confusions_path = repo_root / str(llm_cfg["confusions_path"])
        self.confusions: list[dict[str, Any]] = []
        if confusions_path.exists():
            with confusions_path.open("r", encoding="utf-8") as f:
                self.confusions = json.load(f)
        self._client: Any = None  # created lazily; swapped out in unit tests

    # -- client ---------------------------------------------------------------
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # reads OPENAI_API_KEY from the environment

            self._client = OpenAI(timeout=self.timeout_s)
        return self._client

    def _request(self, messages: list[dict[str, str]]) -> str:
        """One chat completion with exponential-backoff retries."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.client().chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,          # deterministic choices
                    response_format={"type": "json_object"},
                )
                return response.choices[0].message.content or ""
            except Exception as exc:  # network/API errors: back off and retry
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(2.0 ** attempt)
        raise RuntimeError(f"OpenAI request failed after {self.max_retries} tries: {last_exc}")

    # -- main entry point -----------------------------------------------------
    def resolve_utterance(self, events: list[GlossEvent]) -> UtteranceEvent:
        positions: list[Position] = [list(e.top3) for e in events]
        glosses = [e.gloss for e in events]
        confusions = relevant_confusions(self.confusions, positions)
        messages = build_messages(positions, list(self.context), confusions)

        resolved: list[str]
        sentence: str
        used_fallback = False
        error = ""
        raw = ""
        try:
            raw = self._request(messages)
            try:
                resolved, sentence = parse_response(raw, len(positions))
            except ValueError as parse_exc:
                # One corrective retry, then give up on the LLM for this utterance.
                retry_messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content":
                        "That was not valid. Respond again with STRICT JSON only: "
                        '{"resolved_glosses": [...], "sentence": "..."} with exactly '
                        f"{len(positions)} resolved glosses."},
                ]
                raw = self._request(retry_messages)
                try:
                    resolved, sentence = parse_response(raw, len(positions))
                except ValueError as retry_exc:
                    error = f"parse failed twice: {parse_exc} / {retry_exc}"
                    resolved, sentence = fallback_result(positions)
                    used_fallback = True
        except RuntimeError as request_exc:
            error = str(request_exc)
            resolved, sentence = fallback_result(positions)
            used_fallback = True

        self.context.append(sentence)
        self._log({
            "ts": datetime.now().isoformat(timespec="seconds"),
            "glosses": glosses,
            "positions": positions,
            "context": list(self.context)[:-1],
            "confusions": confusions,
            "response": raw,
            "resolved_glosses": resolved,
            "sentence": sentence,
            "fallback": used_fallback,
            "error": error,
        })
        return UtteranceEvent(glosses=glosses, resolved_glosses=resolved,
                              sentence=sentence)

    def _log(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class NoLLM:
    """--no-llm mode: deterministic top-1 joining, same interface, no network."""

    def resolve_utterance(self, events: list[GlossEvent]) -> UtteranceEvent:
        positions = [list(e.top3) for e in events]
        resolved, sentence = fallback_result(positions)
        return UtteranceEvent(glosses=[e.gloss for e in events],
                              resolved_glosses=resolved, sentence=sentence)
