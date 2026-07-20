"""エピソード別の累積報酬推移."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.viz.colors import CLASSICAL_COLOR, QUANTUM_COLOR, SURFACE, TEXT_MUTED

_SERIES_COLORS = {"quantum": QUANTUM_COLOR, "classical": CLASSICAL_COLOR}


def _moving_average(values: list[float], window: int = 10) -> np.ndarray:
    if len(values) < window:
        return np.asarray(values, dtype=np.float64)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def _add_series(fig: go.Figure, name: str, rewards: list[float]) -> None:
    color = _SERIES_COLORS.get(name, TEXT_MUTED)
    episodes = list(range(1, len(rewards) + 1))
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=rewards,
            mode="lines",
            line=dict(color=color, width=1),
            opacity=0.35,
            name=f"{name}(生データ)",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    smoothed = _moving_average(rewards)
    offset = len(rewards) - len(smoothed)
    fig.add_trace(
        go.Scatter(
            x=episodes[offset:],
            y=smoothed,
            mode="lines",
            line=dict(color=color, width=2.5),
            name=name,
            hovertemplate=f"{name} episode=%{{x}}<br>reward=%{{y:.2f}}<extra></extra>",
        )
    )


def build_reward_curve(reward_series: dict[str, list[float]]) -> go.Figure:
    """方策名をキーとしたエピソード報酬列から、報酬推移(移動平均つき)の折れ線グラフを構築する."""
    fig = go.Figure()
    for name, rewards in reward_series.items():
        _add_series(fig, name, rewards)
    fig.update_layout(
        title="エピソード別累積報酬の推移",
        xaxis_title="エピソード",
        yaxis_title="累積報酬",
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
    )
    return fig
