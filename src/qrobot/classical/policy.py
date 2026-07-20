"""古典方策: 2層MLPによる状態特徴量→行動確率."""

from __future__ import annotations

import numpy as np
from pennylane import numpy as pnp


def _softmax(logits):
    shifted = logits - pnp.max(logits)
    exps = pnp.exp(shifted)
    return exps / pnp.sum(exps)


class ClassicalPolicy:
    """量子方策と同じインターフェースを持つ古典MLP方策(REINFORCEの比較対象)."""

    n_actions = 4

    def __init__(self, n_features: int, hidden_dim: int = 8) -> None:
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self._w1_size = hidden_dim * n_features
        self._b1_size = hidden_dim
        self._w2_size = self.n_actions * hidden_dim

    @property
    def n_params(self) -> int:
        return self._w1_size + self._b1_size + self._w2_size + self.n_actions

    def init_params(self, rng: np.random.Generator):
        values = rng.normal(loc=0.0, scale=0.3, size=self.n_params)
        return pnp.array(values, requires_grad=True)

    def _unflatten(self, theta):
        offset = 0
        w1 = theta[offset : offset + self._w1_size].reshape(self.hidden_dim, self.n_features)
        offset += self._w1_size
        b1 = theta[offset : offset + self._b1_size]
        offset += self._b1_size
        w2 = theta[offset : offset + self._w2_size].reshape(self.n_actions, self.hidden_dim)
        offset += self._w2_size
        b2 = theta[offset : offset + self.n_actions]
        return w1, b1, w2, b2

    def action_probs(self, theta, features: np.ndarray):
        """状態特徴量から4方向の行動確率を計算する."""
        w1, b1, w2, b2 = self._unflatten(theta)
        hidden = pnp.tanh(w1 @ pnp.array(features) + b1)
        logits = w2 @ hidden + b2
        return _softmax(logits)
