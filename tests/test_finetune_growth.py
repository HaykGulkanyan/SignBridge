"""Deferred-work guarantee: fine-tuning against a base model whose class count
differs from the recorded gloss set (head growth preserves old classes)."""
from __future__ import annotations

import torch

from finetune import grow_head
from signbridge.model import SignBiLSTM, SignTransformer


class TestGrowHead:
    def test_transformer_growth_preserves_old_logits(self) -> None:
        torch.manual_seed(0)
        model = SignTransformer(feature_dim=102, num_classes=5, sequence_length=8,
                                d_model=32, nhead=2, num_layers=1,
                                dim_feedforward=64, dropout=0.0).eval()
        x = torch.randn(2, 8, 102)
        with torch.no_grad():
            before = model(x)
            grow_head(model, 5, 8)  # 3 new personal glosses
            after = model(x)
        assert after.shape == (2, 8)
        torch.testing.assert_close(after[:, :5], before)

    def test_bilstm_growth(self) -> None:
        torch.manual_seed(0)
        model = SignBiLSTM(feature_dim=102, num_classes=4, hidden_size=16,
                           num_layers=1, dropout=0.0).eval()
        x = torch.randn(2, 8, 102)
        with torch.no_grad():
            before = model(x)
            grow_head(model, 4, 6)
            after = model(x)
        torch.testing.assert_close(after[:, :4], before)

    def test_same_size_is_noop(self) -> None:
        model = SignBiLSTM(feature_dim=102, num_classes=4, hidden_size=16,
                           num_layers=1, dropout=0.0)
        head_before = model.head
        grow_head(model, 4, 4)
        assert model.head is head_before
