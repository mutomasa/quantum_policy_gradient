"""変分量子回路(VQC)の構築."""

from __future__ import annotations

import pennylane as qml


def build_device(n_qubits: int, shots: int | None, noise_prob: float) -> qml.devices.Device:
    """ノイズ有無に応じたPennyLaneデバイスを生成する."""
    if noise_prob > 0.0:
        return qml.device("default.mixed", wires=n_qubits, shots=shots)
    return qml.device("default.qubit", wires=n_qubits, shots=shots)


def _encode_layer(angles) -> None:
    for wire, angle in enumerate(angles):
        qml.RX(angle, wires=wire)


def _entangle_ring(n_qubits: int) -> None:
    if n_qubits < 2:
        return
    for wire in range(n_qubits):
        qml.CNOT(wires=[wire, (wire + 1) % n_qubits])


def _variational_layer(layer_weights, n_qubits: int, noise_prob: float) -> None:
    for wire in range(n_qubits):
        qml.RY(layer_weights[wire, 0], wires=wire)
        qml.RZ(layer_weights[wire, 1], wires=wire)
        if noise_prob > 0.0:
            qml.DepolarizingChannel(noise_prob, wires=wire)
    _entangle_ring(n_qubits)


def build_qnode(n_qubits: int, depth: int, shots: int | None, noise_prob: float):
    """角度エンコーディング + 変分層(depth層) + PauliZ期待値測定のQNodeを構築する."""
    device = build_device(n_qubits, shots, noise_prob)

    @qml.qnode(device, diff_method="best")
    def circuit(weights, angles):
        _encode_layer(angles)
        for layer in range(depth):
            _variational_layer(weights[layer], n_qubits, noise_prob)
        return [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]

    return circuit
