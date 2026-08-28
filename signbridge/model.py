"""Sign classifiers: Transformer encoder (primary) and BiLSTM (baseline).

Both take a batch of keypoint sequences shaped (batch, sequence_length, 102)
and return logits (batch, num_classes) — raw scores, one per training-vocab
gloss, turned into probabilities by softmax (with temperature) downstream.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn


class SignTransformer(nn.Module):
    """Transformer encoder over keypoint sequences.

    How it reads a clip:
      1. Each frame's 102 numbers are projected to a d_model-wide vector.
      2. A LEARNED positional encoding is added (attention alone is order-blind;
         these learned per-position vectors tell it frame 3 comes before 4).
      3. A special [CLS] token is prepended; self-attention lets every frame
         look at every other frame, and the CLS token gathers a summary of the
         whole clip (CLS pooling — same idea as in BERT).
      4. The CLS vector goes through a linear layer -> one logit per gloss.
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        sequence_length: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        # +1 position for the CLS token at index 0.
        self.pos_embedding = nn.Parameter(torch.zeros(1, sequence_length + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm: more stable training
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled clip representation (the CLS vector), before the classifier.

        Split out so multi-task training can attach auxiliary heads to the
        SAME shared representation. forward() below is unchanged in behavior.
        """
        # x: (batch, T, feature_dim)
        h = self.input_proj(x)
        cls = self.cls_token.expand(h.shape[0], -1, -1)
        h = torch.cat([cls, h], dim=1) + self.pos_embedding[:, : h.shape[1] + 1]
        h = self.encoder(h)
        return self.dropout(self.norm(h[:, 0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class SignBiLSTM(nn.Module):
    """Bidirectional LSTM baseline.

    An LSTM reads the sequence frame by frame, keeping a running memory;
    "bidirectional" runs a second LSTM backwards so each position also knows
    what comes later. The final forward and backward memories are concatenated
    and classified.
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size * 2, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled clip representation, before the classifier (see above)."""
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers * 2, batch, hidden) — take the last layer's fwd+bwd.
        last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.dropout(last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class MultiTaskSignModel(nn.Module):
    """Training-only wrapper: shared encoder + gloss head + auxiliary heads.

    The auxiliary heads predict phonological features (handshape, location,
    repetition...) from the SAME pooled representation the gloss head uses, so
    the encoder must learn those distinctions. They are scaffolding: only
    `base` is checkpointed and exported, so every downstream consumer
    (evaluation, calibration, TorchScript/ONNX export, realtime) sees an
    ordinary single-task model and needs no changes.

    forward() returns gloss logits only — identical interface to the base
    model. Training calls forward_multitask() to also get feature logits.
    """

    def __init__(self, base: nn.Module, feature_sizes: dict[str, int],
                 hidden_dim: int) -> None:
        super().__init__()
        self.base = base
        self.aux_heads = nn.ModuleDict({
            name.replace(" ", "_"): nn.Linear(hidden_dim, size)
            for name, size in feature_sizes.items()
        })

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def forward_multitask(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        features = self.base.forward_features(x)
        gloss_logits = self.base.head(features)
        aux = {name: head(features) for name, head in self.aux_heads.items()}
        return gloss_logits, aux


def representation_dim(cfg: dict[str, Any]) -> int:
    """Width of the pooled representation the auxiliary heads attach to."""
    arch = cfg["model"]["arch"]
    if arch == "transformer":
        return int(cfg["model"]["transformer"]["d_model"])
    return int(cfg["model"]["bilstm"]["hidden_size"]) * 2


def build_model(cfg: dict[str, Any], feature_dim: int, num_classes: int) -> nn.Module:
    """Build the architecture selected by config/train.yaml `model.arch`."""
    arch = cfg["model"]["arch"]
    seq_len = int(cfg["data"]["sequence_length"])
    if arch == "transformer":
        p = cfg["model"]["transformer"]
        model: nn.Module = SignTransformer(
            feature_dim=feature_dim,
            num_classes=num_classes,
            sequence_length=seq_len,
            d_model=int(p["d_model"]),
            nhead=int(p["nhead"]),
            num_layers=int(p["num_layers"]),
            dim_feedforward=int(p["dim_feedforward"]),
            dropout=float(p["dropout"]),
        )
    elif arch == "bilstm":
        p = cfg["model"]["bilstm"]
        model = SignBiLSTM(
            feature_dim=feature_dim,
            num_classes=num_classes,
            hidden_size=int(p["hidden_size"]),
            num_layers=int(p["num_layers"]),
            dropout=float(p["dropout"]),
        )
    else:
        raise ValueError(f"Unknown model.arch {arch!r} (use 'transformer' or 'bilstm')")

    n_params = count_parameters(model)
    print(f"Model: {arch}, {n_params / 1e6:.2f}M trainable parameters")
    if n_params > 8_000_000:
        print("[WARN] Parameter budget exceeded (spec: <= 8M for real-time CPU "
              "inference) — reduce d_model/num_layers in config/train.yaml.")
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
