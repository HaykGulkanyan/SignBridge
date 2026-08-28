"""Shared configuration helpers: YAML loading, config hashing, deterministic seeds.

Every entry point (training, extraction, realtime) goes through these functions so
paths, hashing, and seeding behave identically everywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import yaml

# Repository root = parent of the signbridge/ package directory. Using pathlib keeps
# every path Windows-safe (no hardcoded slashes anywhere).
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = REPO_ROOT / "config"
DATA_DIR: Path = REPO_ROOT / "data"
REPORTS_DIR: Path = REPO_ROOT / "reports"
RUNS_DIR: Path = REPO_ROOT / "runs"
LOGS_DIR: Path = REPO_ROOT / "logs"
DATASET_DIR: Path = REPO_ROOT / "ASL_Citizen"


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Load a YAML file into a plain dict; raise a clear error if it is missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{p} must contain a YAML mapping at the top level")
    return loaded


def load_train_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load config/train.yaml (or an explicit override path)."""
    return load_yaml(path or CONFIG_DIR / "train.yaml")


def load_inference_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load config/inference.yaml (or an explicit override path)."""
    return load_yaml(path or CONFIG_DIR / "inference.yaml")


def config_hash(params: dict[str, Any], length: int = 8) -> str:
    """Stable short hash of a parameter dict.

    Used to name the keypoint output directory (data/keypoints-<hash8>) so that
    keypoints extracted with different settings can never be silently mixed:
    different settings -> different hash -> different folder.
    """
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def set_seed(seed: int, *, include_torch: bool = True) -> None:
    """Make randomness reproducible.

    Machine learning uses randomness everywhere (weight init, shuffling,
    augmentation). Fixing the seed makes two runs with the same settings produce
    the same numbers, which is essential for debugging and honest comparisons.
    ``include_torch=False`` lets data-pipeline scripts that don't need torch
    avoid importing it.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # numpy is always installed in practice
        pass
    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def safe_num_workers(requested: int) -> int:
    """Clamp DataLoader workers to a Windows-safe value.

    On Windows each DataLoader worker is a brand-new process that re-imports the
    training script (hence the required ``if __name__ == "__main__"`` guards).
    Too many workers exhausts 16 GB RAM; never exceed cpu_count-1 or 4.
    """
    cpu = os.cpu_count() or 1
    return max(0, min(requested, cpu - 1, 4))
