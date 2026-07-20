"""qrobot.quantum.policy の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.quantum.policy import QuantumPolicy


def test_n_params_matches_circuit_and_readout_layer_sizes():
    policy = QuantumPolicy(n_qubits=4, depth=2)
    circuit_size = 2 * 4 * 2
    readout_w_size = 4 * 4
    readout_b_size = 4
    assert policy.n_params == circuit_size + readout_w_size + readout_b_size


def test_init_params_shape_matches_n_params():
    policy = QuantumPolicy(n_qubits=3, depth=1)
    rng = np.random.default_rng(0)
    theta = policy.init_params(rng)
    assert theta.shape == (policy.n_params,)


def test_action_probs_is_a_valid_probability_distribution():
    policy = QuantumPolicy(n_qubits=4, depth=1)
    rng = np.random.default_rng(0)
    theta = policy.init_params(rng)
    features = np.zeros(11)

    probs = np.asarray(policy.action_probs(theta, features))

    assert probs.shape == (4,)
    assert np.all(probs >= -1e-9)
    assert np.isclose(probs.sum(), 1.0)


def test_expectation_values_length_matches_qubit_count():
    policy = QuantumPolicy(n_qubits=3, depth=1)
    rng = np.random.default_rng(0)
    theta = policy.init_params(rng)
    features = np.zeros(11)

    expvals = policy.expectation_values(theta, features)

    assert len(expvals) == 3
