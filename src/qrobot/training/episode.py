"""1エピソード分のロールアウト(状態遷移の記録)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qrobot.env.actions import Action
from qrobot.env.features import extract_features
from qrobot.env.grid_world import GridWorld


@dataclass
class EpisodeResult:
    """1エピソード分の特徴量・行動・報酬・軌跡の記録."""

    features: list[np.ndarray] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    positions: list[tuple[int, int]] = field(default_factory=list)
    reason: str = "running"

    @property
    def total_reward(self) -> float:
        return float(sum(self.rewards))

    @property
    def length(self) -> int:
        return len(self.actions)

    @property
    def succeeded(self) -> bool:
        return self.reason == "goal"


def sample_action(probs: np.ndarray, rng: np.random.Generator) -> Action:
    """行動確率分布から1つの行動をサンプリングする."""
    weights = np.asarray(probs, dtype=np.float64)
    weights = np.clip(weights, 0.0, None)
    weights = weights / weights.sum()
    return Action(int(rng.choice(len(weights), p=weights)))


def run_episode(env: GridWorld, policy, theta, rng: np.random.Generator) -> EpisodeResult:
    """方策thetaのもとで1エピソード分の環境をロールアウトする."""
    state = env.reset()
    episode = EpisodeResult(positions=[(state.x, state.y)])
    for _ in range(env.max_steps):
        features = extract_features(env.layout, state)
        probs = policy.action_probs(theta, features)
        action = sample_action(np.asarray(probs, dtype=np.float64), rng)
        result = env.step(action)

        episode.features.append(features)
        episode.actions.append(action)
        episode.rewards.append(result.reward)
        episode.positions.append((result.state.x, result.state.y))
        episode.reason = result.reason

        state = result.state
        if result.done:
            break
    return episode
