"""各セルにおける行動確率(推奨方向と確信度)のヒートマップ."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.env.actions import Action
from qrobot.env.features import extract_features
from qrobot.env.grid_generator import GridLayout
from qrobot.env.grid_world import RobotState
from qrobot.viz.colors import DANGER_COLOR, OBSTACLE_COLOR, SEQUENTIAL_BLUE, SURFACE, TEXT_PRIMARY
from qrobot.viz.grid_base import add_start_goal_markers, discrete_colorscale

_ARROW_SYMBOLS = {Action.UP: "↑", Action.DOWN: "↓", Action.LEFT: "←", Action.RIGHT: "→"}


def _best_action(layout: GridLayout, policy, theta, x: int, y: int) -> tuple[float, Action]:
    state = RobotState(x=x, y=y, battery=1.0, steps=0)
    features = extract_features(layout, state)
    probs = np.asarray(policy.action_probs(theta, features), dtype=np.float64)
    best = Action(int(np.argmax(probs)))
    return float(probs[best]), best


def _sweep_confidence_and_arrows(
    layout: GridLayout, policy, theta
) -> tuple[np.ndarray, np.ndarray]:
    size = layout.size
    confidence = np.full((size, size), np.nan)
    arrows = np.full((size, size), "", dtype=object)
    for y in range(size):
        for x in range(size):
            if layout.obstacles[y, x]:
                continue
            prob, action = _best_action(layout, policy, theta, x, y)
            confidence[y, x] = prob
            arrows[y, x] = _ARROW_SYMBOLS[action]
    return confidence, arrows


def _mark_obstacles(fig: go.Figure, layout: GridLayout) -> None:
    ys, xs = np.where(layout.obstacles)
    if len(xs) == 0:
        return
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=dict(size=22, color=OBSTACLE_COLOR, symbol="square"),
            name="障害物",
            hoverinfo="skip",
        )
    )


def _outline_danger_cells(fig: go.Figure, layout: GridLayout) -> None:
    ys, xs = np.where(layout.danger & ~layout.obstacles)
    for x, y in zip(xs, ys, strict=True):
        fig.add_shape(
            type="rect",
            x0=x - 0.5,
            x1=x + 0.5,
            y0=y - 0.5,
            y1=y + 0.5,
            line=dict(color=DANGER_COLOR, width=2),
            fillcolor="rgba(0,0,0,0)",
        )


def build_action_probability_heatmap(layout: GridLayout, policy, theta) -> go.Figure:
    """各セルで方策が最も確信を持つ行動とその確率をヒートマップ表示する."""
    confidence, arrows = _sweep_confidence_and_arrows(layout, policy, theta)

    fig = go.Figure(
        data=go.Heatmap(
            z=confidence,
            colorscale=discrete_colorscale(SEQUENTIAL_BLUE),
            zmin=0.25,
            zmax=1.0,
            colorbar=dict(title="確信度"),
            text=arrows,
            texttemplate="%{text}",
            textfont=dict(size=16, color=TEXT_PRIMARY),
            hovertemplate="(%{x}, %{y}) 確信度=%{z:.2f}<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    _mark_obstacles(fig, layout)
    _outline_danger_cells(fig, layout)
    add_start_goal_markers(fig, layout)
    fig.update_layout(
        title="行動確率ヒートマップ(矢印=推奨方向、色=確信度)",
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        xaxis=dict(showgrid=False, zeroline=False, visible=False, scaleanchor="y"),
        yaxis=dict(showgrid=False, zeroline=False, visible=False, autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=40, b=60),
    )
    return fig
