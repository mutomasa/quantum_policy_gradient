"""qrobot.classical.policy の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.classical.policy import ClassicalPolicy


def test_n_params_matches_two_layer_mlp_sizes():
    policy = ClassicalPolicy(n_features=11, hidden_dim=8)
    w1_size = 8 * 11
    b1_size = 8
    w2_size = 4 * 8
    b2_size = 4
    assert policy.n_params == w1_size + b1_size + w2_size + b2_size


def test_init_params_shape_matches_n_params():
    policy = ClassicalPolicy(n_features=11, hidden_dim=8)
    rng = np.random.default_rng(0)
    theta = policy.init_params(rng)
    assert theta.shape == (policy.n_params,)


def test_action_probs_is_a_valid_probability_distribution():
    policy = ClassicalPolicy(n_features=11, hidden_dim=8)
    rng = np.random.default_rng(0)
    theta = policy.init_params(rng)
    features = np.zeros(11)

    probs = np.asarray(policy.action_probs(theta, features))

    assert probs.shape == (4,)
    assert np.all(probs >= 0.0)
    assert np.isclose(probs.sum(), 1.0)
