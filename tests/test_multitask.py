"""Stage 6: multi-task scaffolding must add capability without changing the
single-task path in any way."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from signbridge.model import (
    MultiTaskSignModel,
    SignBiLSTM,
    SignTransformer,
    representation_dim,
)
from signbridge.phono import (
    MISSING,
    PHONO_FEATURES,
    build_feature_vocab,
    coverage_report,
    _clean,
)


def make_base(num_classes: int = 5) -> SignTransformer:
    torch.manual_seed(0)
    return SignTransformer(feature_dim=102, num_classes=num_classes,
                           sequence_length=8, d_model=32, nhead=2,
                           num_layers=1, dim_feedforward=64, dropout=0.0).eval()


class TestNoRegressionToSingleTask:
    def test_forward_unchanged_by_feature_split(self) -> None:
        # forward() must equal head(forward_features(x)) exactly — the refactor
        # that exposed the shared representation must not alter predictions.
        model = make_base()
        x = torch.randn(3, 8, 102)
        with torch.no_grad():
            direct = model(x)
            composed = model.head(model.forward_features(x))
        torch.testing.assert_close(direct, composed)

    def test_bilstm_forward_unchanged(self) -> None:
        torch.manual_seed(0)
        model = SignBiLSTM(feature_dim=102, num_classes=4, hidden_size=16,
                           num_layers=1, dropout=0.0).eval()
        x = torch.randn(3, 8, 102)
        with torch.no_grad():
            torch.testing.assert_close(model(x), model.head(model.forward_features(x)))

    def test_wrapper_forward_matches_base(self) -> None:
        # The wrapper's forward() is the interface everything downstream uses;
        # it must be indistinguishable from the base model's.
        base = make_base()
        wrapped = MultiTaskSignModel(base, {"Handshape": 3}, hidden_dim=32).eval()
        x = torch.randn(4, 8, 102)
        with torch.no_grad():
            torch.testing.assert_close(wrapped(x), base(x))

    def test_aux_heads_absent_from_base_state_dict(self) -> None:
        # Only the base is checkpointed, so exports stay single-task shaped.
        base = make_base()
        wrapped = MultiTaskSignModel(base, {"Handshape": 3, "Contact": 2}, hidden_dim=32)
        assert not any("aux_heads" in k for k in wrapped.base.state_dict())
        fresh = make_base()
        fresh.load_state_dict(wrapped.base.state_dict())  # must load cleanly


class TestMultiTaskForward:
    def test_shapes(self) -> None:
        base = make_base()
        sizes = {"Handshape": 6, "Major Location": 4}
        wrapped = MultiTaskSignModel(base, sizes, hidden_dim=32).eval()
        x = torch.randn(2, 8, 102)
        with torch.no_grad():
            gloss, aux = wrapped.forward_multitask(x)
        assert gloss.shape == (2, 5)
        assert aux["Handshape"].shape == (2, 6)
        assert aux["Major_Location"].shape == (2, 4)

    def test_representation_dim(self) -> None:
        cfg_t = {"model": {"arch": "transformer", "transformer": {"d_model": 256}}}
        cfg_b = {"model": {"arch": "bilstm", "bilstm": {"hidden_size": 128}}}
        assert representation_dim(cfg_t) == 256
        assert representation_dim(cfg_b) == 256  # bidirectional => 2x hidden


class TestMaskedLoss:
    def test_missing_targets_contribute_nothing(self) -> None:
        # The core guarantee: unannotated clips (ASL Citizen) must not push the
        # auxiliary heads at all.
        torch.manual_seed(0)
        logits = torch.randn(4, 3, requires_grad=True)
        crit = torch.nn.CrossEntropyLoss(ignore_index=MISSING)
        all_missing = torch.full((4,), MISSING, dtype=torch.int64)
        loss = crit(logits, all_missing)
        assert torch.isnan(loss) or float(loss) == 0.0

    def test_partial_annotation_matches_subset_loss(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4, 3)
        targets = torch.tensor([1, MISSING, 2, MISSING])
        crit = torch.nn.CrossEntropyLoss(ignore_index=MISSING)
        masked = crit(logits, targets)
        subset = torch.nn.CrossEntropyLoss()(logits[[0, 2]], torch.tensor([1, 2]))
        torch.testing.assert_close(masked, subset)


class TestFeatureVocab:
    def manifest(self) -> pd.DataFrame:
        rows = []
        for i in range(6):
            rows.append({
                "role": "train", "corpus": "semlex",
                "Handshape": ["v", "5", "y"][i % 3],
                "Contact": float(i % 2),
                "Sign Type": "One Handed",           # single category -> dropped
                "Flexion": None,
            })
        rows.append({"role": "train", "corpus": "aslcitizen", "Handshape": None,
                     "Contact": None, "Sign Type": None, "Flexion": None})
        df = pd.DataFrame(rows)
        for f in PHONO_FEATURES:
            if f not in df.columns:
                df[f] = None
        return df

    def test_vocab_built_from_training_rows(self) -> None:
        v = build_feature_vocab(self.manifest())
        assert set(v["Handshape"]) == {"v", "5", "y"}
        assert set(v["Contact"]) == {"0", "1"}          # floats collapsed
        assert "Sign Type" not in v                      # single category
        assert "Flexion" not in v                        # never annotated

    def test_binary_float_normalization(self) -> None:
        assert _clean(1.0) == "1"
        assert _clean("0.0") == "0"
        assert _clean("Fully Open") == "fully open"
        assert _clean(None) is None
        assert _clean("nan") is None

    def test_coverage_counts_unannotated_rows(self) -> None:
        m = self.manifest()
        cov = coverage_report(m, build_feature_vocab(m))
        # 6 of 7 training rows annotated (the ASL Citizen row has none)
        assert cov["Handshape"]["annotated"] == 6
        assert 0.8 < cov["Handshape"]["coverage"] < 0.9
