"""特徴量ベクトルの角度エンコーディング."""

from __future__ import annotations

import numpy as np


def _fold_average(features: np.ndarray, n_qubits: int) -> np.ndarray:
    """量子ビット数が特徴量数より少ない場合、特徴量をn_qubit個のグループに折り畳んで平均する."""
    groups = np.array_split(features, n_qubits)
    return np.array([group.mean() for group in groups], dtype=np.float64)


def _repeat_cyclically(features: np.ndarray, n_qubits: int) -> np.ndarray:
    """量子ビット数が特徴量数以上の場合、特徴量を周期的に繰り返す(data re-uploading)."""
    indices = np.arange(n_qubits) % features.shape[0]
    return features[indices]


def angle_encode(features: np.ndarray, n_qubits: int) -> np.ndarray:
    """正規化済み特徴量ベクトルを量子ビット数分の回転角(ラジアン)へ変換する."""
    n_features = features.shape[0]
    if n_qubits >= n_features:
        selected = _repeat_cyclically(features, n_qubits)
    else:
        selected = _fold_average(features, n_qubits)
    return selected * np.pi
