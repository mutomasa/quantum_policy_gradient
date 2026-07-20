"""学習経過(エピソード別の報酬・損失・期待値)の記録."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qrobot.training.episode import EpisodeResult


@dataclass
class TrainingHistory:
    """エピソードごとの学習指標を蓄積する."""

    episode_rewards: list[float] = field(default_factory=list)
    episode_lengths: list[int] = field(default_factory=list)
    episode_success: list[bool] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    mean_expectations: list[np.ndarray] = field(default_factory=list)
    last_episode: EpisodeResult | None = None
    final_theta: object = None

    def record(
        self,
        episode: EpisodeResult,
        loss: float,
        expvals: np.ndarray | None = None,
    ) -> None:
        """1エピソード分の学習結果を記録する."""
        self.episode_rewards.append(episode.total_reward)
        self.episode_lengths.append(episode.length)
        self.episode_success.append(episode.succeeded)
        self.losses.append(loss)
        if expvals is not None:
            self.mean_expectations.append(expvals)
        self.last_episode = episode

    @property
    def success_rate(self) -> float:
        if not self.episode_success:
            return 0.0
        return sum(self.episode_success) / len(self.episode_success)
