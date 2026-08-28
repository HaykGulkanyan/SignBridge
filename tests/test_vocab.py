"""Gloss normalization + matching rules: variants, compounds, aliases."""
from __future__ import annotations

from pathlib import Path

import pytest

from signbridge.vocab import (
    load_vocab,
    match_vocab,
    normalize_gloss,
    strip_variant,
    suggest_near_misses,
)


class TestNormalize:
    def test_uppercase(self) -> None:
        assert normalize_gloss("hello") == "HELLO"

    def test_hyphens_apostrophes_spaces(self) -> None:
        assert normalize_gloss("DON'T-UNDERSTAND") == "DONTUNDERSTAND"
        assert normalize_gloss("GOOD MORNING") == "GOODMORNING"
        assert normalize_gloss("SEE-YOU-LATER") == "SEEYOULATER"

    def test_unicode_apostrophe(self) -> None:
        assert normalize_gloss("DON’T") == "DONT"

    def test_semlex_conventions(self) -> None:
        # R2: one normalizer for both corpora — Sem-Lex lowercase+underscore
        # forms must land on ASL Citizen's uppercase-concatenated forms.
        assert normalize_gloss("eat_1") == "EAT1"
        assert normalize_gloss("long_time") == "LONGTIME"
        assert normalize_gloss("dining_room") == "DININGROOM"
        assert normalize_gloss("not-cooperate") == "NOTCOOPERATE"
        assert normalize_gloss("leave_alone") == "LEAVEALONE"


class TestStripVariant:
    def test_numeric_suffix(self) -> None:
        assert strip_variant("SPECIAL1") == ("SPECIAL", 1)
        assert strip_variant("FILE23") == ("FILE", 23)

    def test_no_suffix(self) -> None:
        assert strip_variant("HELLO") == ("HELLO", None)


class TestMatchVocab:
    def test_exact_match(self) -> None:
        r = match_vocab(["HELLO"], {"HELLO", "OTHER"})
        assert r.matched == {"HELLO": ["HELLO"]}
        assert r.missing == []

    def test_variant_folding_includes_all_variants(self) -> None:
        r = match_vocab(["SPECIAL"], {"SPECIAL1", "SPECIAL2", "OTHER"})
        assert sorted(r.matched["SPECIAL"]) == ["SPECIAL1", "SPECIAL2"]
        assert r.dataset_to_target == {"SPECIAL1": "SPECIAL", "SPECIAL2": "SPECIAL"}

    def test_compound_normalization(self) -> None:
        r = match_vocab(["DON'T-UNDERSTAND"], {"DONTUNDERSTAND"})
        assert r.matched["DON'T-UNDERSTAND"] == ["DONTUNDERSTAND"]

    def test_missing_reported_not_fatal(self) -> None:
        r = match_vocab(["HELLO", "UNICORN"], {"HELLO"})
        assert r.missing == ["UNICORN"]

    def test_alias_applied_when_present(self) -> None:
        r = match_vocab(["GOODBYE"], {"BYE"}, {"GOODBYE": ["BYE"]})
        assert r.matched["GOODBYE"] == ["BYE"]

    def test_invalid_alias_reported(self) -> None:
        r = match_vocab(["GOODBYE"], {"HELLO"}, {"GOODBYE": ["NOPE"]})
        assert r.invalid_aliases == {"GOODBYE": ["NOPE"]}
        assert "GOODBYE" in r.missing

    def test_duplicate_claim_raises(self) -> None:
        # Two vocab words claiming the same dataset gloss is a config error.
        with pytest.raises(ValueError, match="claimed by both"):
            match_vocab(["HELLO", "HI"], {"HELLO"}, {"HI": ["HELLO"]})

    def test_labels_never_from_filenames(self) -> None:
        # Matching operates purely on gloss strings — a filename-looking string
        # must not match anything.
        r = match_vocab(["HELLO"], {"12345-HELLO 2.mp4"})
        assert r.missing == ["HELLO"]


class TestLoadVocab:
    def test_yaml_boolean_rejected(self, tmp_path: Path) -> None:
        # Unquoted YES/NO are YAML booleans — must be a loud error, never a
        # silent TRUE/FALSE substitution.
        p = tmp_path / "vocab.yaml"
        p.write_text("categories:\n  basic:\n    - YES\n", encoding="utf-8")
        with pytest.raises(ValueError, match="quote it"):
            load_vocab(p)

    def test_quoted_and_dedup(self, tmp_path: Path) -> None:
        p = tmp_path / "vocab.yaml"
        p.write_text(
            'categories:\n  a:\n    - "YES"\n    - HELLO\n  b:\n    - HELLO\n',
            encoding="utf-8",
        )
        vocab, category_of = load_vocab(p)
        assert vocab == ["YES", "HELLO"]
        assert category_of["HELLO"] == "a"  # first category wins


class TestNearMisses:
    def test_substring_hint(self) -> None:
        assert "BYE" in suggest_near_misses("GOODBYE", {"BYE", "ZEBRA"})

    def test_prefix_hint(self) -> None:
        assert "WORRY" in suggest_near_misses("WORRIED", {"WORRY", "ZEBRA"})

    def test_no_junk(self) -> None:
        assert suggest_near_misses("EMERGENCY", {"ZEBRA"}) == []
