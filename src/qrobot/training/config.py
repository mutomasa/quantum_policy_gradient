"""学習設定."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PolicyKind = Literal["quantum", "classical"]


@dataclass(frozen=True)
class TrainingConfig:
    """グリッド環境・方策・REINFORCE学習のハイパーパラメータ."""

    policy_kind: PolicyKind = "quantum"
    grid_size: int = 5
    obstacle_rate: float = 0.2
    danger_rate: float = 0.1
    n_qubits: int = 4
    depth: int = 2
    shots: int | None = None
    noise_prob: float = 0.0
    hidden_dim: int = 8
    learning_rate: float = 0.05
    gamma: float = 0.95
    n_episodes: int = 200
    seed: int = 0
