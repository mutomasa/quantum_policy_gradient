"""学習ループの構築と実行."""

from __future__ import annotations

import numpy as np

from qrobot.env.grid_generator import generate_layout
from qrobot.env.grid_world import GridWorld
from qrobot.quantum.policy import QuantumPolicy
from qrobot.training.config import TrainingConfig
from qrobot.training.episode import EpisodeResult, run_episode
from qrobot.training.history import TrainingHistory
from qrobot.training.policy_factory import build_policy
from qrobot.training.reinforce import reinforce_step


def build_env(config: TrainingConfig) -> GridWorld:
    """設定からグリッド環境を構築する(レイアウトはseed依存で再現可能)."""
    rng = np.random.default_rng(config.seed)
    layout = generate_layout(
        size=config.grid_size,
        obstacle_rate=config.obstacle_rate,
        danger_rate=config.danger_rate,
        rng=rng,
    )
    return GridWorld(layout=layout)


def _mean_expectation(policy, theta, episode: EpisodeResult) -> np.ndarray | None:
    """量子方策の場合、エピソード中のPauliZ期待値の平均を返す."""
    if not isinstance(policy, QuantumPolicy):
        return None
    expvals = np.stack(
        [np.asarray(policy.expectation_values(theta, features)) for features in episode.features]
    )
    return expvals.mean(axis=0)


def train(config: TrainingConfig) -> TrainingHistory:
    """REINFORCEによる学習ループを実行し、学習経過を返す."""
    env = build_env(config)
    policy = build_policy(config)
    rng = np.random.default_rng(config.seed)
    theta = policy.init_params(rng)

    history = TrainingHistory()
    for _ in range(config.n_episodes):
        episode = run_episode(env, policy, theta, rng)
        expvals = _mean_expectation(policy, theta, episode)
        theta, loss = reinforce_step(policy, theta, episode, config.gamma, config.learning_rate)
        history.record(episode, loss, expvals)

    history.final_theta = theta
    return history
