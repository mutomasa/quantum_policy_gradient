"""REINFORCE(方策勾配法)によるパラメータ更新."""

from __future__ import annotations

import pennylane as qml
from pennylane import numpy as pnp

from qrobot.training.episode import EpisodeResult
from qrobot.training.returns import compute_returns, normalize_returns


def episode_loss(policy, theta, episode: EpisodeResult, returns) -> pnp.tensor:
    """方策勾配の目的関数(-Σ log π(a|s)・G)を計算する."""
    loss = pnp.array(0.0)
    for features, action, g in zip(episode.features, episode.actions, returns, strict=True):
        probs = policy.action_probs(theta, features)
        loss = loss - pnp.log(probs[int(action)] + 1e-10) * g
    return loss / len(episode.actions)


def _unwrap_gradient(grads):
    if isinstance(grads, tuple):
        return grads[0]
    return grads


def reinforce_step(
    policy,
    theta,
    episode: EpisodeResult,
    gamma: float,
    learning_rate: float,
) -> tuple[object, float]:
    """1エピソード分の経験からthetaを1ステップ更新する."""
    returns = normalize_returns(compute_returns(episode.rewards, gamma))

    def loss_fn(th):
        return episode_loss(policy, th, episode, returns)

    grads = _unwrap_gradient(qml.grad(loss_fn)(theta))
    new_theta = theta - learning_rate * grads
    new_theta = pnp.array(new_theta, requires_grad=True)
    return new_theta, float(loss_fn(theta))
