"""量子方策: 状態特徴量→行動確率."""

from __future__ import annotations

import numpy as np
from pennylane import numpy as pnp

from qrobot.quantum.circuit import build_qnode
from qrobot.quantum.encoding import angle_encode


def _softmax(logits):
    shifted = logits - pnp.max(logits)
    exps = pnp.exp(shifted)
    return exps / pnp.sum(exps)


class QuantumPolicy:
    """変分量子回路 + 古典読み出し層による方策."""

    n_actions = 4

    def __init__(
        self,
        n_qubits: int,
        depth: int,
        shots: int | None = None,
        noise_prob: float = 0.0,
    ) -> None:
        self.n_qubits = n_qubits
        self.depth = depth
        self.shots = shots
        self.noise_prob = noise_prob
        self._circuit = build_qnode(n_qubits, depth, shots, noise_prob)
        self._circuit_size = depth * n_qubits * 2
        self._readout_w_size = self.n_actions * n_qubits

    @property
    def n_params(self) -> int:
        return self._circuit_size + self._readout_w_size + self.n_actions

    def init_params(self, rng: np.random.Generator):
        values = rng.normal(loc=0.0, scale=0.1, size=self.n_params)
        return pnp.array(values, requires_grad=True)

    def _unflatten(self, theta):
        circuit_w = theta[: self._circuit_size].reshape(self.depth, self.n_qubits, 2)
        offset = self._circuit_size
        readout_w = theta[offset : offset + self._readout_w_size].reshape(self.n_actions, self.n_qubits)
        offset += self._readout_w_size
        readout_b = theta[offset : offset + self.n_actions]
        return circuit_w, readout_w, readout_b

    def expectation_values(self, theta, features: np.ndarray):
        """回路出力(各量子ビットのPauliZ期待値)を返す."""
        circuit_w, _, _ = self._unflatten(theta)
        angles = angle_encode(features, self.n_qubits)
        return pnp.stack(self._circuit(circuit_w, angles))

    def action_probs(self, theta, features: np.ndarray):
        """状態特徴量から4方向の行動確率を計算する."""
        circuit_w, readout_w, readout_b = self._unflatten(theta)
        angles = angle_encode(features, self.n_qubits)
        expvals = pnp.stack(self._circuit(circuit_w, angles))
        logits = readout_w @ expvals + readout_b
        return _softmax(logits)
