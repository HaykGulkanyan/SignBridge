"""Phase-2 merge rules: R3 namespacing, cleaning, matching, manifest invariants."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from signbridge.merge import (
    PHONO_COLUMNS,
    build_class_keys,
    build_manifest,
    clean_semlex,
    match_semlex,
    namespace_signer,
    pick_unseen_holdout,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestNamespacing:
    def test_prefixes(self) -> None:
        assert namespace_signer("semlex", 42) == "semlex_42"
        assert namespace_signer("aslcitizen", "P42") == "aslcitizen_P42"

    def test_same_raw_id_never_collides(self) -> None:
        # THE R3 case: signer "42" exists in both corpora as different people.
        assert namespace_signer("semlex", "42") != namespace_signer("aslcitizen", "42")

    def test_unknown_corpus_raises(self) -> None:
        with pytest.raises(ValueError):
            namespace_signer("other", 1)


def semlex_meta(rows):
    base = {c: None for c in PHONO_COLUMNS}
    return pd.DataFrame([
        {"video_id": v, "signer_id": s, "split": sp, "label_type": lt,
         "label": l, "duration": 1500.0, **base}
        for v, s, sp, lt, l in rows
    ])


class TestCleanSemlex:
    def test_label_type_filter_and_dedupe(self) -> None:
        meta = semlex_meta([
            ("a", 1, "train", "asllex", "eat_1"),
            ("a", 1, "train", "asllex", "eat_1"),     # duplicate row
            ("b", 1, "train", "signbank", "963"),     # excluded
            ("c", 1, "train", "freetext", "selfie"),  # excluded
        ])
        out, stats = clean_semlex(meta)
        assert list(out["video_id"]) == ["a"]
        assert stats["non_asllex_excluded"] == 2
        assert stats["duplicate_rows_dropped"] == 1

    def test_conflicting_labels_excluded(self) -> None:
        meta = semlex_meta([
            ("a", 1, "train", "asllex", "eat_1"),
            ("a", 1, "val", "asllex", "drink"),   # same video, different label
            ("b", 1, "train", "asllex", "water"),
        ])
        out, stats = clean_semlex(meta)
        assert list(out["video_id"]) == ["b"]
        assert stats["conflicting_label_videos_excluded"] == 1


def aslc_index(rows):
    return pd.DataFrame([
        {"video_file": f"{i}-X.mp4", "npy": f"{i}-X.npy", "target": t,
         "dataset_gloss": g, "split": sp, "participant": p}
        for i, (t, g, sp, p) in enumerate(rows)
    ])


class TestMatching:
    def test_underscore_and_variant_matching(self) -> None:
        index = aslc_index([("FOOD", "EAT1", "train", "P1"), ("DARK", "DARK", "train", "P1")])
        keys = build_class_keys(index, ["FOOD", "DARK"])
        m, amb = match_semlex(pd.Series(["eat_1", "dark_2", "zebra"]), keys)
        assert m == {"eat_1": "FOOD", "dark_2": "DARK"}
        assert amb == {}

    def test_film_excluded_for_video(self) -> None:
        # user decision: VIDEO takes 'movie' only; 'film' must not match even
        # though FILM is one of VIDEO's folded ASL Citizen glosses.
        index = aslc_index([("VIDEO", "FILM", "train", "P1"),
                            ("VIDEO", "MOVIE1", "train", "P1")])
        keys = build_class_keys(index, ["VIDEO"])
        m, _ = match_semlex(pd.Series(["film", "movie"]), keys)
        assert "film" not in m
        assert m["movie"] == "VIDEO"

    def test_ambiguous_never_merged(self) -> None:
        index = aslc_index([("A", "GLOSSX", "train", "P1"), ("B", "GLOSSX2", "train", "P1")])
        keys = build_class_keys(index, ["A", "B"])
        m, amb = match_semlex(pd.Series(["glossx"]), keys)
        assert m == {}
        assert amb == {"glossx": ["A", "B"]}


class TestManifest:
    def build(self, tmp_path: Path):
        meta = semlex_meta([
            ("v1", 1, "train", "asllex", "eat_1"),
            ("v2", 2, "val", "asllex", "eat_2"),
            ("v3", 3, "test", "asllex", "eat_1"),
            ("v4", 4, "train", "asllex", "eat_1"),  # smallest signer -> holdout
        ])
        for split in ("train", "val", "test"):
            (tmp_path / split).mkdir(exist_ok=True)
        for vid, split in (("v1", "train"), ("v2", "val"), ("v3", "test"), ("v4", "train")):
            (tmp_path / split / f"{vid}.webm").touch()
        index = aslc_index([
            ("FOOD", "EAT1", "train", "P1"), ("FOOD", "EAT1", "val", "P2"),
            ("FOOD", "EAT2", "test", "P3"),
        ])
        return build_manifest(meta, tmp_path, index, "kp-aslc", ["FOOD"],
                              holdout_min_clips=1)

    def test_invariants(self, tmp_path: Path) -> None:
        manifest, report = self.build(tmp_path)
        # every signer is namespaced
        assert manifest["signer"].str.match(r"^(semlex|aslcitizen)_").all()
        # no signer appears under both namespaces (R3)
        raw = manifest["signer"].str.split("_", n=1).str[1]
        ns = manifest["signer"].str.split("_", n=1).str[0]
        per_raw = pd.DataFrame({"raw": raw, "ns": ns}).groupby("raw")["ns"].nunique()
        # (semlex ids are ints, aslc are P-prefixed, so overlap is impossible;
        # the assert still guards against future id-scheme changes)
        assert (per_raw == 1).all()
        # ASL Citizen test signers never appear in the training role
        train = set(manifest.loc[manifest["role"] == "train", "signer"])
        test = set(manifest.loc[manifest["role"] == "test", "signer"])
        unseen = set(manifest.loc[manifest["role"] == "semlex_unseen", "signer"])
        assert not (train & test)
        assert not (train & unseen)
        # semlex train+val -> role train; semlex test -> held out
        sem = manifest[manifest["corpus"] == "semlex"]
        assert set(sem.loc[sem["source_split"] == "test", "role"]) <= {"semlex_test", "semlex_unseen"}

    def test_holdout_signer_fully_excluded(self, tmp_path: Path) -> None:
        manifest, report = self.build(tmp_path)
        held = {f"semlex_{s}" for s in report["unseen_holdout_signers"]}
        assert held
        rows = manifest[manifest["signer"].isin(held)]
        assert set(rows["role"]) == {"semlex_unseen"}


REAL_MANIFEST = DATA_DIR / "merged_manifest.csv"


@pytest.mark.skipif(not REAL_MANIFEST.exists(), reason="merged manifest not built")
class TestRealManifest:
    def test_real_manifest_invariants(self) -> None:
        m = pd.read_csv(REAL_MANIFEST, dtype=str, keep_default_na=False)
        assert m["signer"].str.match(r"^(semlex|aslcitizen)_").all()
        train = set(m.loc[m["role"] == "train", "signer"])
        assert not (train & set(m.loc[m["role"] == "test", "signer"]))
        assert not (train & set(m.loc[m["role"] == "semlex_unseen", "signer"]))
        # ASL Citizen test clips never appear under any training role
        aslc_test_files = set(m.loc[(m["corpus"] == "aslcitizen") & (m["role"] == "test"), "npy"])
        train_files = set(m.loc[m["role"] == "train", "npy"])
        assert not (aslc_test_files & train_files)
