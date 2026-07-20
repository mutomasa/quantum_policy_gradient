"""qrobot.quantum.circuit の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.quantum.circuit import build_qnode


def test_build_qnode_returns_one_expectation_value_per_qubit_in_range():
    n_qubits, depth = 3, 2
    circuit = build_qnode(n_qubits=n_qubits, depth=depth, shots=None, noise_prob=0.0)
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(depth, n_qubits, 2))
    angles = rng.uniform(-np.pi, np.pi, size=n_qubits)

    result = circuit(weights, angles)

    assert len(result) == n_qubits
    for value in result:
        assert -1.0 - 1e-9 <= float(value) <= 1.0 + 1e-9


def test_build_qnode_runs_with_zero_weights():
    n_qubits, depth = 2, 1
    circuit = build_qnode(n_qubits=n_qubits, depth=depth, shots=None, noise_prob=0.0)
    weights = np.zeros((depth, n_qubits, 2))
    angles = np.array([0.5, -0.3])

    result = circuit(weights, angles)

    assert len(result) == n_qubits


def test_build_qnode_with_noise_runs_without_error():
    n_qubits, depth = 2, 1
    circuit = build_qnode(n_qubits=n_qubits, depth=depth, shots=None, noise_prob=0.05)
    weights = np.zeros((depth, n_qubits, 2))
    angles = np.array([0.1, 0.2])

    result = circuit(weights, angles)

    assert len(result) == n_qubits
    for value in result:
        assert -1.0 - 1e-6 <= float(value) <= 1.0 + 1e-6
