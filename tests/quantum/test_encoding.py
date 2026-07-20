"""qrobot.quantum.encoding の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.quantum.encoding import angle_encode


def test_angle_encode_repeats_cyclically_when_more_qubits_than_features():
    features = np.array([0.1, -0.2, 0.3])
    angles = angle_encode(features, n_qubits=5)
    expected_features = features[np.array([0, 1, 2, 0, 1])]
    assert angles.shape == (5,)
    assert np.allclose(angles, expected_features * np.pi)


def test_angle_encode_folds_and_averages_when_fewer_qubits_than_features():
    features = np.array([0.0, 1.0, 0.0, 1.0])
    angles = angle_encode(features, n_qubits=2)
    assert angles.shape == (2,)
    assert np.allclose(angles, np.array([0.5, 0.5]) * np.pi)


def test_angle_encode_stays_within_pi_for_normalized_input():
    rng = np.random.default_rng(0)
    features = rng.uniform(-1.0, 1.0, size=11)
    angles = angle_encode(features, n_qubits=4)
    assert np.all(np.abs(angles) <= np.pi + 1e-9)
