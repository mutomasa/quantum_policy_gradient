"""qrobot.training.trainer の単体テスト."""

from __future__ import annotations

from qrobot.training.config import TrainingConfig
from qrobot.training.trainer import build_env, train


def test_build_env_matches_configured_grid_size():
    config = TrainingConfig(grid_size=5, seed=1)
    env = build_env(config)
    assert env.size == 5


def test_train_classical_records_one_history_entry_per_episode():
    config = TrainingConfig(policy_kind="classical", grid_size=4, n_episodes=3, seed=0)
    history = train(config)
    assert len(history.episode_rewards) == 3
    assert len(history.episode_lengths) == 3
    assert len(history.losses) == 3
    assert history.final_theta is not None
    assert history.mean_expectations == []


def test_train_quantum_records_mean_expectation_per_episode():
    config = TrainingConfig(
        policy_kind="quantum", grid_size=3, n_qubits=2, depth=1, n_episodes=2, seed=0
    )
    history = train(config)
    assert len(history.mean_expectations) == 2
    assert history.mean_expectations[0].shape == (2,)
