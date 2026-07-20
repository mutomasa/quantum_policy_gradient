"""割引累積報酬(リターン)の計算."""

from __future__ import annotations

import numpy as np


def compute_returns(rewards: list[float], gamma: float) -> np.ndarray:
    """各時刻tからの割引累積報酬G_tを計算する."""
    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def normalize_returns(returns: np.ndarray) -> np.ndarray:
    """リターンを平均0・分散1に正規化する(学習安定化のベースライン)."""
    std = float(returns.std())
    if std < 1e-8:
        return returns - returns.mean()
    return (returns - returns.mean()) / std
