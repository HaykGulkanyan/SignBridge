"""Gloss vocabulary: normalization and matching rules for ASL Citizen.

The dataset's gloss names differ from our vocab spelling in three ways, and this
module implements the exact matching rules from the spec:

1. Numeric variant suffixes: SPECIAL1, ELEVATOR2 are *different signs* for the
   same word. We strip trailing digits for matching and, when several variants
   match one target word, ALL their videos are folded into that single class.
2. Compound glosses are concatenated without separators (DONTLIKE, WASHHANDS).
   We therefore normalize BOTH sides: uppercase, strip hyphens, apostrophes,
   and spaces — so vocab DON'T-UNDERSTAND matches dataset DONTUNDERSTAND.
3. True synonyms need a manual alias map (config/gloss_aliases.yaml); every
   alias target must be a gloss that really exists in the split CSVs.

Labels ALWAYS come from the Gloss column of the split CSVs — never from
filenames (filenames like "8006032738002744-SOCCER 2.mp4" are unreliable).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Characters removed during normalization (order-independent single pass).
# Underscore included for Sem-Lex conventions (eat_1, long_time) — R2 requires
# ONE normalizer unifying both corpora: eat_1 -> EAT1, long_time -> LONGTIME.
_STRIP_RE = re.compile(r"[-_'’\s]+")
# A trailing run of digits marks a sign variant (SPECIAL1 -> SPECIAL).
_VARIANT_RE = re.compile(r"^(.*?)(\d+)$")


def normalize_gloss(gloss: str) -> str:
    """Canonical comparison form: uppercase, no hyphens/apostrophes/spaces.

    normalize_gloss("DON'T-UNDERSTAND") == "DONTUNDERSTAND"
    normalize_gloss("Good-Morning")     == "GOODMORNING"
    """
    return _STRIP_RE.sub("", gloss.strip().upper())


def strip_variant(gloss: str) -> tuple[str, int | None]:
    """Split a trailing numeric variant suffix.

    strip_variant("SPECIAL1") -> ("SPECIAL", 1)
    strip_variant("HELLO")    -> ("HELLO", None)
    A purely numeric gloss (unlikely) is returned unchanged.
    """
    m = _VARIANT_RE.match(gloss)
    if m and m.group(1):
        return m.group(1), int(m.group(2))
    return gloss, None


def load_vocab(path: Path | str) -> tuple[list[str], dict[str, str]]:
    """Load config/vocab.yaml.

    Returns (unique ordered gloss list, gloss -> category map). Raises if the
    deduplicated list disagrees with itself case-insensitively or is empty.
    """
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    categories: dict[str, list[str]] = raw["categories"]
    ordered: list[str] = []
    category_of: dict[str, str] = {}
    seen: set[str] = set()
    for cat, words in categories.items():
        for w in words:
            if isinstance(w, bool):
                # YAML 1.1 parses unquoted YES/NO/TRUE/FALSE/ON/OFF as booleans,
                # silently corrupting the vocabulary. Force explicit quoting.
                raise ValueError(
                    f"Vocabulary entry in category {cat!r} parsed as a boolean — "
                    'quote it in vocab.yaml (e.g. "YES", "NO", "TRUE", "FALSE").'
                )
            w = str(w).strip().upper()
            if w in seen:
                continue  # spec: de-duplicate repeats across categories
            seen.add(w)
            ordered.append(w)
            category_of[w] = cat
    if not ordered:
        raise ValueError(f"Vocabulary at {path} is empty")
    return ordered, category_of


def load_aliases(path: Path | str) -> dict[str, list[str]]:
    """Load config/gloss_aliases.yaml -> {VOCAB-WORD: [DATASET_GLOSS, ...]}."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    aliases = raw.get("aliases") or {}
    return {
        str(word).strip().upper(): [str(g).strip().upper() for g in targets]
        for word, targets in aliases.items()
    }


@dataclass
class MatchResult:
    """Outcome of matching the target vocab against the dataset glosses."""

    # target word -> list of dataset glosses (variants/aliases) folded into it
    matched: dict[str, list[str]] = field(default_factory=dict)
    # target words with no dataset gloss at all
    missing: list[str] = field(default_factory=list)
    # alias entries whose target gloss does not exist in the CSVs (config errors)
    invalid_aliases: dict[str, list[str]] = field(default_factory=dict)
    # dataset gloss -> target word (inverse map, for labeling video rows)
    dataset_to_target: dict[str, str] = field(default_factory=dict)


def match_vocab(
    vocab_words: list[str],
    dataset_glosses: set[str],
    aliases: dict[str, list[str]] | None = None,
) -> MatchResult:
    """Match target vocab words against the set of glosses present in the CSVs.

    Matching order per word:
      1. exact normalized match (HELLO -> HELLO)
      2. variant match: dataset gloss whose variant-stripped normalized form
         equals the normalized word (SPECIAL1, SPECIAL2 -> SPECIAL) — ALL
         matching variants are folded into the single target class
      3. manual aliases (validated against the dataset gloss set)

    A dataset gloss is only ever assigned to one target (first vocab word wins,
    in vocab order); a duplicate claim raises, because it means two vocab words
    would train on identical videos.
    """
    aliases = aliases or {}
    result = MatchResult()

    # Precompute normalized lookup tables for the dataset side.
    # norm form -> dataset glosses with exactly that form
    exact_index: dict[str, list[str]] = {}
    # variant-stripped norm form -> dataset glosses that reduce to it
    variant_index: dict[str, list[str]] = {}
    for g in sorted(dataset_glosses):
        n = normalize_gloss(g)
        exact_index.setdefault(n, []).append(g)
        base, variant = strip_variant(n)
        if variant is not None:
            variant_index.setdefault(base, []).append(g)

    for word in vocab_words:
        n = normalize_gloss(word)
        found: list[str] = []
        found.extend(exact_index.get(n, []))
        found.extend(variant_index.get(n, []))

        for target in aliases.get(word, []):
            if target in dataset_glosses:
                if target not in found:
                    found.append(target)
            else:
                result.invalid_aliases.setdefault(word, []).append(target)

        if found:
            result.matched[word] = found
            for g in found:
                prev = result.dataset_to_target.get(g)
                if prev is not None and prev != word:
                    raise ValueError(
                        f"Dataset gloss {g!r} claimed by both {prev!r} and "
                        f"{word!r}; fix config/gloss_aliases.yaml"
                    )
                result.dataset_to_target[g] = word
        else:
            result.missing.append(word)

    return result


def suggest_near_misses(
    word: str, dataset_glosses: set[str], limit: int = 8
) -> list[str]:
    """Cheap suggestions for manual aliasing of an unmatched vocab word.

    Lists dataset glosses whose normalized form contains the word (or vice
    versa), or shares a >=4-character prefix (catches WORRIED ~ WORRY). These
    are HINTS for a human; they are never applied automatically.
    """
    n = normalize_gloss(word)
    hits: list[str] = []
    for g in sorted(dataset_glosses):
        gn, _ = strip_variant(normalize_gloss(g))
        if not gn or len(gn) < 3:
            continue
        substr = n in gn or gn in n
        prefix = len(n) >= 4 and len(gn) >= 4 and n[:4] == gn[:4]
        if substr or prefix:
            hits.append(g)
    return hits[:limit]
