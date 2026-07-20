"""qrobot.training.episode の単体テスト."""

from __future__ import annotations

import numpy as np
import pytest

from qrobot.env.actions import Action
from qrobot.env.grid_generator import GridLayout
from qrobot.env.grid_world import GridWorld
from qrobot.training.episode import run_episode, sample_action


def test_sample_action_picks_the_only_nonzero_action():
    rng = np.random.default_rng(0)
    probs = np.array([0.0, 1.0, 0.0, 0.0])
    for _ in range(5):
        assert sample_action(probs, rng) == Action.DOWN


class _AlwaysRightPolicy:
    def action_probs(self, theta, features):
        return np.array([0.0, 0.0, 0.0, 1.0])


def test_run_episode_reaches_goal_with_deterministic_policy():
    size = 3
    obstacles = np.zeros((size, size), dtype=bool)
    danger = np.zeros((size, size), dtype=bool)
    layout = GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=(2, 0))
    env = GridWorld(layout=layout, battery_drain=0.0, max_steps=10)
    policy = _AlwaysRightPolicy()
    rng = np.random.default_rng(0)

    episode = run_episode(env, policy, theta=None, rng=rng)

    assert episode.succeeded
    assert episode.positions[-1] == (2, 0)
    assert episode.length == 2
    assert episode.total_reward == pytest.approx(-0.05 + 10.0)
