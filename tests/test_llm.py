"""LLM module: prompt assembly, candidate formatting, JSON parsing, fallback."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from signbridge.events import GlossEvent
from signbridge.llm import (
    FEW_SHOT,
    NoLLM,
    SentenceGenerator,
    build_messages,
    build_user_message,
    fallback_result,
    format_positions,
    parse_response,
    relevant_confusions,
)

POSITIONS = [
    [("ME", 0.95), ("MY", 0.03), ("YOU", 0.01)],
    [("GO", 0.91), ("COME", 0.05), ("MOVE", 0.02)],
]


class TestFormatting:
    def test_format_positions(self) -> None:
        text = format_positions(POSITIONS)
        assert text.splitlines() == [
            "1. ME (0.95) | MY (0.03) | YOU (0.01)",
            "2. GO (0.91) | COME (0.05) | MOVE (0.02)",
        ]

    def test_user_message_sections(self) -> None:
        msg = build_user_message(POSITIONS, ["I am here."], [("GO", "COME")])
        assert "Known confusable pairs: GO<->COME" in msg
        assert "Recent conversation:\n- I am here." in msg
        assert msg.endswith(format_positions(POSITIONS))

    def test_user_message_omits_empty_sections(self) -> None:
        msg = build_user_message(POSITIONS, [], [])
        assert "confusable" not in msg and "conversation" not in msg
        assert msg.startswith("Positions:")

    def test_relevant_confusions_filters(self) -> None:
        confusions = [{"pair": ["GO", "COME"]}, {"pair": ["CAT", "DOG"]}]
        assert relevant_confusions(confusions, POSITIONS) == [("GO", "COME")]


class TestBuildMessages:
    def test_structure(self) -> None:
        messages = build_messages(POSITIONS, [], [])
        # system + 5 few-shot (user, assistant) pairs + final user
        assert len(messages) == 1 + 2 * len(FEW_SHOT) + 1
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"
        assert [m["role"] for m in messages[1:-1]] == ["user", "assistant"] * len(FEW_SHOT)

    def test_few_shot_answers_are_valid_json(self) -> None:
        for _, assistant in FEW_SHOT:
            obj = json.loads(assistant)
            assert isinstance(obj["resolved_glosses"], list)
            assert isinstance(obj["sentence"], str)


class TestParseResponse:
    VALID = '{"resolved_glosses": ["ME", "GO"], "sentence": "I am going."}'

    def test_valid(self) -> None:
        assert parse_response(self.VALID, 2) == (["ME", "GO"], "I am going.")

    def test_code_fenced(self) -> None:
        assert parse_response(f"```json\n{self.VALID}\n```", 2)[1] == "I am going."

    def test_surrounding_prose(self) -> None:
        assert parse_response(f"Sure! Here it is: {self.VALID} Hope that helps.", 2)[0] == ["ME", "GO"]

    def test_lowercase_glosses_normalized(self) -> None:
        text = '{"resolved_glosses": ["me", "go"], "sentence": "ok"}'
        assert parse_response(text, 2)[0] == ["ME", "GO"]

    @pytest.mark.parametrize("bad", [
        "no json here",
        '{"resolved_glosses": "ME GO", "sentence": "x"}',      # not a list
        '{"resolved_glosses": ["ME"], "sentence": "x"}',       # wrong length
        '{"resolved_glosses": ["ME", "GO"], "sentence": ""}',  # empty sentence
        '{"resolved_glosses": ["ME", "GO"]}',                  # missing sentence
        '{"resolved_glosses": ["ME", 3], "sentence": "x"}',    # non-string gloss
    ])
    def test_rejects(self, bad: str) -> None:
        with pytest.raises(ValueError):
            parse_response(bad, 2)


class TestFallback:
    def test_join_top1(self) -> None:
        resolved, sentence = fallback_result(POSITIONS)
        assert resolved == ["ME", "GO"]
        assert sentence == "ME GO"

    def test_no_llm_class(self) -> None:
        events = [GlossEvent(p[0][0], p[0][1], p, float(i))
                  for i, p in enumerate(POSITIONS)]
        utt = NoLLM().resolve_utterance(events)
        assert utt.glosses == ["ME", "GO"]
        assert utt.resolved_glosses == ["ME", "GO"]
        assert utt.sentence == "ME GO"


# ---------------------------------------------------------------------------
# SentenceGenerator with a mocked OpenAI client (no network)
# ---------------------------------------------------------------------------


def make_generator(tmp_path: Path, max_retries: int = 1) -> SentenceGenerator:
    cfg = {"llm": {
        "model": "gpt-4o-mini", "timeout_s": 1.0, "max_retries": max_retries,
        "context_sentences": 6, "confusions_path": "reports/confusions.json",
        "log_path": "logs/llm_requests.jsonl",
    }}
    return SentenceGenerator(cfg, tmp_path)


class FakeClient:
    """Yields queued responses, or raises queued exceptions."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[list[dict[str, str]]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["messages"])
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=outcome))])


def events() -> list[GlossEvent]:
    return [GlossEvent(p[0][0], p[0][1], p, float(i))
            for i, p in enumerate(POSITIONS)]


class TestSentenceGenerator:
    GOOD = '{"resolved_glosses": ["ME", "GO"], "sentence": "I am going."}'

    def test_success_path_and_logging(self, tmp_path: Path) -> None:
        gen = make_generator(tmp_path)
        gen._client = FakeClient([self.GOOD])
        utt = gen.resolve_utterance(events())
        assert utt.sentence == "I am going."
        assert utt.resolved_glosses == ["ME", "GO"]
        record = json.loads((tmp_path / "logs" / "llm_requests.jsonl")
                            .read_text(encoding="utf-8").splitlines()[0])
        assert record["resolved_glosses"] == ["ME", "GO"]
        assert record["fallback"] is False

    def test_malformed_then_retry_succeeds(self, tmp_path: Path) -> None:
        gen = make_generator(tmp_path)
        gen._client = FakeClient(["not json at all", self.GOOD])
        utt = gen.resolve_utterance(events())
        assert utt.sentence == "I am going."
        # the retry message demands strict JSON
        assert "STRICT JSON" in gen._client.calls[1][-1]["content"]

    def test_malformed_twice_falls_back(self, tmp_path: Path) -> None:
        gen = make_generator(tmp_path)
        gen._client = FakeClient(["garbage", "more garbage"])
        utt = gen.resolve_utterance(events())
        assert utt.sentence == "ME GO"           # deterministic fallback
        assert utt.resolved_glosses == ["ME", "GO"]
        record = json.loads((tmp_path / "logs" / "llm_requests.jsonl")
                            .read_text(encoding="utf-8").splitlines()[0])
        assert record["fallback"] is True

    def test_network_failure_falls_back(self, tmp_path: Path) -> None:
        gen = make_generator(tmp_path, max_retries=2)
        gen._client = FakeClient([ConnectionError("boom"), ConnectionError("boom")])
        utt = gen.resolve_utterance(events())
        assert utt.sentence == "ME GO"

    def test_context_window_carries_previous_sentences(self, tmp_path: Path) -> None:
        gen = make_generator(tmp_path)
        gen._client = FakeClient([self.GOOD, self.GOOD])
        gen.resolve_utterance(events())
        gen.resolve_utterance(events())
        final_user = gen._client.calls[1][-1]["content"]
        assert "Recent conversation:" in final_user
        assert "I am going." in final_user
