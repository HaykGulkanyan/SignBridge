"""Dataset and DataLoader plumbing for keypoint sequences.

A Dataset is PyTorch's "list of examples"; a DataLoader batches and shuffles it,
optionally with worker processes. Each example here is one extracted clip:
(T, 51, 2) keypoints -> resampled to sequence_length -> flattened to
(sequence_length, 102) float32, plus an integer class label.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .augment import augment_sequence
from .config import DATA_DIR, config_hash, safe_num_workers
from .keypoints import EXTRACTION_PARAMS, FEATURE_DIM, resample_sequence


@dataclass
class ClipItem:
    """One training example: where it lives, what it is, how much it counts."""

    npy_path: Path
    label: int
    weight: float = 1.0  # per-sample weight (personal recordings get > 1)


def resolve_keypoints_dir(configured: str | Path) -> Path:
    """Resolve the keypoints directory ('auto' = match the current config hash)."""
    if str(configured) != "auto":
        p = Path(configured)
        if not (p / "index.csv").exists():
            raise FileNotFoundError(f"No index.csv in configured keypoints dir {p}")
        return p
    expected = DATA_DIR / f"keypoints-{config_hash(EXTRACTION_PARAMS)}"
    if (expected / "index.csv").exists():
        return expected
    candidates = [d for d in sorted(DATA_DIR.glob("keypoints-*")) if (d / "index.csv").exists()]
    raise FileNotFoundError(
        f"Keypoints dir {expected} not found (current extraction-config hash). "
        f"Existing dirs: {[str(c) for c in candidates] or 'none'} — run "
        "scripts\\extract_keypoints.py, or set data.keypoints_dir explicitly."
    )


def load_training_vocab(vocab_resolved_path: Path | str) -> list[str]:
    """The TRAINING vocabulary (sorted): defines the model's output classes."""
    with Path(vocab_resolved_path).open("r", encoding="utf-8") as f:
        resolved = json.load(f)
    vocab: list[str] = resolved["training_vocab"]
    if not vocab:
        raise ValueError("training_vocab is empty — run scripts\\filter_vocab.py")
    return vocab


def load_split_items(
    keypoints_dir: Path, vocab: list[str], split: str
) -> tuple[list[ClipItem], pd.DataFrame]:
    """Clip items for one official split, labels taken from index.csv targets."""
    index = pd.read_csv(keypoints_dir / "index.csv", dtype=str, keep_default_na=False)
    label_of = {g: i for i, g in enumerate(vocab)}
    sub = index[(index["split"] == split) & (index["target"].isin(label_of))]
    items = [
        ClipItem(npy_path=keypoints_dir / r.npy, label=label_of[r.target])
        for r in sub.itertuples(index=False)
    ]
    return items, sub


def load_manifest_items(
    manifest_path: Path | str, vocab: list[str], role: str
) -> tuple[list[ClipItem], pd.DataFrame]:
    """Clip items for one role of the merged manifest (Phase 2).

    Rows are filtered to the given vocabulary and role; each row's keypoint
    file is resolved via its own kp_dir column (corpora live in different
    keypoint directories). Rows whose .npy does not exist yet (quality-gated
    or not extracted) are dropped with a count printed.
    """
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    label_of = {g: i for i, g in enumerate(vocab)}
    sub = manifest[(manifest["role"] == role) & manifest["target"].isin(label_of)]
    items: list[ClipItem] = []
    missing = 0
    for r in sub.itertuples(index=False):
        npy = DATA_DIR / r.kp_dir / r.npy
        if npy.exists():
            items.append(ClipItem(npy_path=npy, label=label_of[r.target]))
        else:
            missing += 1
    if missing:
        print(f"  [{role}] {missing} manifest clips have no keypoints "
              "(quality-gated or not extracted) — dropped")
    return items, sub


class KeypointDataset(Dataset):
    """Clips -> fixed-length model-ready tensors, with optional augmentation.

    Augmentation only runs when `train=True` (never on val/test — evaluation
    must see the data as-is). Each worker gets a distinct deterministic RNG.
    """

    def __init__(
        self,
        items: list[ClipItem],
        sequence_length: int,
        augment_cfg: dict[str, Any] | None = None,
        train: bool = False,
        seed: int = 42,
    ) -> None:
        self.items = items
        self.sequence_length = sequence_length
        self.augment_cfg = augment_cfg
        self.train = train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float]:
        item = self.items[idx]
        seq = np.load(item.npy_path).astype(np.float32)  # (T, 51, 2)
        if self.train and self.augment_cfg is not None:
            # Fresh per-call RNG: deterministic across runs, different per epoch
            # is unnecessary — variety comes from the random draws per index.
            rng = np.random.default_rng(
                (self.seed * 1_000_003 + idx * 7919 + int(torch.randint(0, 2**31, ()).item()))
                % (2**63)
            )
            seq = augment_sequence(seq, self.augment_cfg, rng)
        seq = resample_sequence(seq, self.sequence_length)
        x = torch.from_numpy(seq.reshape(self.sequence_length, FEATURE_DIM))
        return x, item.label, item.weight


class MultiTaskKeypointDataset(KeypointDataset):
    """Stage-6 dataset: same tensors as KeypointDataset plus feature targets.

    Returns a 4-tuple (x, gloss_label, weight, phono_targets). Kept as a
    separate class so the single-task path keeps its 3-tuple contract and
    every existing consumer (training, evaluation, export) is unaffected.
    """

    def __init__(self, *args: Any, phono: np.ndarray | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # (N, n_features) int64; -1 marks "not annotated" and is ignored by loss
        self.phono = phono

    def __getitem__(self, idx: int):  # type: ignore[override]
        x, label, weight = super().__getitem__(idx)
        targets = (torch.from_numpy(self.phono[idx].astype(np.int64))
                   if self.phono is not None else torch.empty(0, dtype=torch.int64))
        return x, label, weight, targets


def load_manifest_items_multitask(
    manifest_path: Path | str, vocab: list[str], role: str,
    feature_vocab: dict[str, dict[str, int]],
) -> tuple[list[ClipItem], np.ndarray, pd.DataFrame]:
    """Manifest items plus their encoded phonological targets, aligned."""
    from .phono import MISSING, _clean

    manifest = pd.read_csv(manifest_path, low_memory=False)
    label_of = {g: i for i, g in enumerate(vocab)}
    sub = manifest[(manifest["role"] == role) & manifest["target"].isin(label_of)]
    items: list[ClipItem] = []
    rows: list[list[int]] = []
    missing = 0
    for r in sub.itertuples(index=False):
        npy = DATA_DIR / r.kp_dir / r.npy
        if not npy.exists():
            missing += 1
            continue
        items.append(ClipItem(npy_path=npy, label=label_of[r.target]))
        rows.append([
            feature_vocab[f].get(_clean(getattr(r, f.replace(" ", "_"), None)), MISSING)
            for f in feature_vocab
        ])
    if missing:
        print(f"  [{role}] {missing} manifest clips have no keypoints — dropped")
    return items, np.asarray(rows, dtype=np.int64), sub


def class_counts(items: list[ClipItem], num_classes: int) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.int64)
    for it in items:
        counts[it.label] += 1
    return counts


def balancing_plan(
    counts: np.ndarray, threshold: float
) -> tuple[bool, np.ndarray]:
    """Decide whether class balancing is needed and compute per-class weights.

    Spec rule: balance when the rarest class has fewer than `threshold` (40%)
    of the MEDIAN class sample count. Weights are inverse-frequency, normalized
    to mean 1 so the effective learning rate is unchanged.
    """
    present = counts[counts > 0]
    if len(present) == 0:
        return False, np.ones_like(counts, dtype=np.float64)
    median = float(np.median(present))
    needed = bool(present.min() < threshold * median)
    weights = np.where(counts > 0, median / np.maximum(counts, 1), 0.0)
    weights = weights / max(weights[counts > 0].mean(), 1e-8)
    return needed, weights


def make_loader(
    dataset: KeypointDataset,
    batch_size: int,
    *,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    sampler: WeightedRandomSampler | None = None,
    seed: int = 42,
) -> DataLoader:
    """Build a Windows-safe DataLoader (spawned workers, seeded shuffling)."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=safe_num_workers(num_workers),
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        persistent_workers=safe_num_workers(num_workers) > 0,
    )


def make_balanced_sampler(
    items: list[ClipItem], class_weights: np.ndarray, seed: int = 42
) -> WeightedRandomSampler:
    """Sample rare-class clips more often (per-sample weight = its class weight
    times its own sample weight, so personal recordings can also count more)."""
    weights = [float(class_weights[it.label]) * it.weight for it in items]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights, num_samples=len(items), replacement=True, generator=generator
    )
