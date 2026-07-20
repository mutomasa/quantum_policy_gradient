"""qrobot.training.returns の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.training.returns import compute_returns, normalize_returns


def test_compute_returns_matches_manual_discounted_sum():
    rewards = [1.0, 1.0, 1.0]
    gamma = 0.5
    returns = compute_returns(rewards, gamma)
    expected = np.array([1 + 0.5 * 1 + 0.25 * 1, 1 + 0.5 * 1, 1.0])
    assert np.allclose(returns, expected)


def test_compute_returns_handles_empty_rewards():
    assert compute_returns([], 0.9).shape == (0,)


def test_normalize_returns_standardizes_variable_values():
    returns = np.array([1.0, 2.0, 3.0])
    normalized = normalize_returns(returns)
    assert np.isclose(normalized.mean(), 0.0, atol=1e-9)
    assert np.isclose(normalized.std(), 1.0, atol=1e-9)


def test_normalize_returns_centers_constant_values_without_dividing_by_zero():
    returns = np.array([5.0, 5.0, 5.0])
    normalized = normalize_returns(returns)
    assert np.allclose(normalized, 0.0)
