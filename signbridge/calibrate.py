"""Confidence calibration: temperature scaling + Expected Calibration Error.

A raw neural network is usually over-confident: it says "95%" and is right only
80% of the time. Temperature scaling fixes this with ONE learned number T: we
divide the logits by T before softmax. T > 1 softens probabilities; T is fitted
on the VALIDATION set (never test) by minimizing cross-entropy — it cannot
change which class ranks first, only how confident the model claims to be.

Expected Calibration Error (ECE) measures the problem: bucket predictions by
confidence and compare each bucket's average confidence with its actual
accuracy; ECE is the weighted average gap (0 = perfectly calibrated).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class TemperatureScaler(nn.Module):
    """Wraps logits -> logits / T with a single learnable T (kept positive)."""

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.log(torch.tensor(float(init_temperature))))

    @property
    def temperature(self) -> float:
        return float(self.log_t.exp().item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp()


def fit_temperature(
    logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100
) -> float:
    """Fit T on validation logits/labels with L-BFGS; returns the fitted T."""
    scaler = TemperatureScaler()
    ce = nn.CrossEntropyLoss()
    logits = logits.detach().float()
    labels = labels.detach().long()
    optimizer = torch.optim.LBFGS([scaler.log_t], lr=0.05, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = ce(scaler(logits), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return scaler.temperature


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """ECE over top-1 predictions. probs: (N, C) softmax outputs."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(edges[:-1], edges[1:]):
        # right-inclusive bins so confidence 1.0 lands in the last bin
        mask = (confidences > lo) & (confidences <= hi)
        if not mask.any():
            continue
        ece += (mask.sum() / n) * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def calibrated_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Numpy softmax(logits / T) — used by realtime inference and evaluation."""
    z = logits / max(temperature, 1e-6)
    z = z - z.max(axis=-1, keepdims=True)  # subtract max for numeric stability
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
