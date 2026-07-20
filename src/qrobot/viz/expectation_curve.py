"""量子回路の期待値(各量子ビットのPauliZ期待値)推移."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.viz.colors import CATEGORICAL_SLOTS, SURFACE


def build_expectation_curve(mean_expectations: list[np.ndarray]) -> go.Figure:
    """エピソードごとの平均PauliZ期待値を量子ビットごとの折れ線で表示する."""
    fig = go.Figure()
    if not mean_expectations:
        return fig

    values = np.stack(mean_expectations)
    n_episodes, n_qubits = values.shape
    episodes = list(range(1, n_episodes + 1))

    for qubit in range(n_qubits):
        color = CATEGORICAL_SLOTS[qubit % len(CATEGORICAL_SLOTS)]
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=values[:, qubit],
                mode="lines",
                name=f"qubit {qubit}",
                line=dict(color=color, width=2),
                hovertemplate=f"qubit {qubit} episode=%{{x}}<br>⟨Z⟩=%{{y:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(
        title="量子回路の期待値(⟨Z⟩)推移",
        xaxis_title="エピソード",
        yaxis_title="PauliZ期待値",
        yaxis=dict(range=[-1.05, 1.05]),
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
    )
    return fig
