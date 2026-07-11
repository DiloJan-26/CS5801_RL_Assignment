"""Shared utility functions for training, evaluation, and result handling."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create a directory and its parents if needed, then return its Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def compute_discounted_returns(
    rewards: list[float],
    gamma: float,
    normalize: bool = False,
) -> torch.Tensor:
    """Compute discounted returns from a sequence of episode rewards."""
    if not rewards:
        return torch.empty(0, dtype=torch.float32)

    returns: list[float] = []
    running_return = 0.0
    for reward in reversed(rewards):
        running_return = reward + gamma * running_return
        returns.append(running_return)
    returns.reverse()

    returns_tensor = torch.tensor(returns, dtype=torch.float32)
    if normalize:
        returns_tensor = (
            returns_tensor - returns_tensor.mean()
        ) / (returns_tensor.std(unbiased=False) + 1e-8)
    return returns_tensor


def append_episode_reward(
    records: list[dict[str, Any]],
    algorithm: str,
    seed: int,
    episode: int,
    reward: float,
) -> None:
    """Append one episode reward record to an in-memory record list."""
    records.append(
        {
            "algorithm": algorithm,
            "seed": seed,
            "episode": episode,
            "reward": reward,
        }
    )


def save_episode_rewards(
    records: list[dict[str, Any]],
    output_csv: str | os.PathLike[str],
) -> pd.DataFrame:
    """Save episode reward records to CSV and return the DataFrame."""
    output_path = Path(output_csv)
    if output_path.parent:
        ensure_dir(output_path.parent)

    dataframe = pd.DataFrame(records)
    dataframe.to_csv(output_path, index=False)
    return dataframe


def to_tensor(
    array: Any,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert input data to a PyTorch tensor with the requested dtype."""
    if isinstance(array, torch.Tensor):
        return array.to(dtype=dtype)
    return torch.as_tensor(array, dtype=dtype)


def moving_average(values: list[float] | np.ndarray, window: int) -> np.ndarray:
    """Compute a rolling moving average with partial windows at the start."""
    values_array = np.asarray(values)
    if window <= 1:
        return values_array
    return (
        pd.Series(values_array)
        .rolling(window=window, min_periods=1)
        .mean()
        .to_numpy()
    )
