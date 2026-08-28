"""Structured events emitted by the realtime pipeline.

These are the contract the future web layer will consume unchanged: the
realtime module produces GlossEvents while you sign and an UtteranceEvent when
you pause; the CLI (or any other consumer) just subscribes to them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GlossEvent:
    """One recognized sign."""

    gloss: str                                  # top-1 gloss
    confidence: float                           # calibrated top-1 confidence
    top3: list[tuple[str, float]]               # [(gloss, calibrated conf), ...]
    t: float                                    # seconds (monotonic clock)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UtteranceEvent:
    """One finished utterance (ended by a pause), after LLM post-processing."""

    glosses: list[str]                          # raw top-1 gloss sequence
    resolved_glosses: list[str] = field(default_factory=list)  # LLM's choices
    sentence: str = ""                          # natural-English rendering

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
