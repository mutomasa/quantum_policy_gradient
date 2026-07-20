"""qrobot.training.reinforce の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.classical.policy import ClassicalPolicy
from qrobot.env.actions import Action
from qrobot.training.episode import EpisodeResult
from qrobot.training.reinforce import reinforce_step


def _fake_episode() -> EpisodeResult:
    return EpisodeResult(
        features=[np.zeros(11), np.zeros(11)],
        actions=[Action.UP, Action.RIGHT],
        rewards=[1.0, 1.0],
        positions=[(0, 0), (0, 1), (1, 1)],
        reason="goal",
    )


def test_reinforce_step_updates_theta_and_returns_finite_loss():
    policy = ClassicalPolicy(n_features=11, hidden_dim=4)
    rng = np.random.default_rng(0)
    theta = policy.init_params(rng)
    episode = _fake_episode()

    new_theta, loss = reinforce_step(policy, theta, episode, gamma=0.9, learning_rate=0.1)

    assert np.isfinite(loss)
    assert not np.allclose(np.asarray(new_theta), np.asarray(theta))
