"""設定から量子/古典方策インスタンスを生成する."""

from __future__ import annotations

from qrobot.classical.policy import ClassicalPolicy
from qrobot.env.features import FEATURE_NAMES
from qrobot.quantum.policy import QuantumPolicy
from qrobot.training.config import TrainingConfig


def build_policy(config: TrainingConfig):
    """設定に応じてQuantumPolicyまたはClassicalPolicyを生成する."""
    n_features = len(FEATURE_NAMES)
    if config.policy_kind == "quantum":
        return QuantumPolicy(
            n_qubits=config.n_qubits,
            depth=config.depth,
            shots=config.shots,
            noise_prob=config.noise_prob,
        )
    return ClassicalPolicy(n_features=n_features, hidden_dim=config.hidden_dim)
