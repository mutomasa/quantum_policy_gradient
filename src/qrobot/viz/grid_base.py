"""グリッド背景(障害物・危険区域・スタート/ゴール)の共通描画部品."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.env.grid_generator import GridLayout
from qrobot.viz.colors import (
    DANGER_COLOR,
    FREE_CELL_COLOR,
    GOAL_COLOR,
    OBSTACLE_COLOR,
    START_COLOR,
    SURFACE,
    TEXT_PRIMARY,
)

FREE, OBSTACLE, DANGER = 0, 1, 2


def cell_categories(layout: GridLayout) -> np.ndarray:
    """各セルを自由(0)・障害物(1)・危険区域(2)に分類したグリッドを返す."""
    categories = np.full((layout.size, layout.size), FREE, dtype=int)
    categories[layout.danger & ~layout.obstacles] = DANGER
    categories[layout.obstacles] = OBSTACLE
    return categories


def discrete_colorscale(colors: list[str]) -> list[list]:
    """離散カテゴリ用にPlotlyの連続colorscaleを階段状へ変換する."""
    n = len(colors)
    scale: list[list] = []
    for i, color in enumerate(colors):
        scale.append([i / n, color])
        scale.append([(i + 1) / n, color])
    return scale


def build_grid_figure(layout: GridLayout, title: str | None = None) -> go.Figure:
    """障害物・危険区域・スタート・ゴールを描画したベースとなる図を構築する."""
    categories = cell_categories(layout)
    colors = [FREE_CELL_COLOR, OBSTACLE_COLOR, DANGER_COLOR]
    fig = go.Figure(
        data=go.Heatmap(
            z=categories,
            colorscale=discrete_colorscale(colors),
            zmin=0,
            zmax=len(colors),
            showscale=False,
            hoverinfo="skip",
            xgap=2,
            ygap=2,
        )
    )
    add_start_goal_markers(fig, layout)
    fig.update_layout(
        title=title,
        plot_bgcolor=SURFACE,
        paper_bgcolor=SURFACE,
        xaxis=dict(showgrid=False, zeroline=False, visible=False, scaleanchor="y"),
        yaxis=dict(showgrid=False, zeroline=False, visible=False, autorange="reversed"),
        margin=dict(l=10, r=10, t=40 if title else 10, b=10),
    )
    return fig


def add_start_goal_markers(fig: go.Figure, layout: GridLayout) -> None:
    """スタート・ゴール地点のマーカーを図に追加する."""
    fig.add_trace(
        go.Scatter(
            x=[layout.start[0]],
            y=[layout.start[1]],
            mode="markers+text",
            marker=dict(size=16, color=START_COLOR, symbol="circle", line=dict(width=2, color=TEXT_PRIMARY)),
            text=["S"],
            textposition="middle center",
            textfont=dict(color=TEXT_PRIMARY, size=10),
            name="スタート",
            hovertemplate="スタート (%{x}, %{y})<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[layout.goal[0]],
            y=[layout.goal[1]],
            mode="markers+text",
            marker=dict(size=16, color=GOAL_COLOR, symbol="star", line=dict(width=2, color=TEXT_PRIMARY)),
            text=["G"],
            textposition="middle center",
            textfont=dict(color="#ffffff", size=10),
            name="ゴール",
            hovertemplate="ゴール (%{x}, %{y})<extra></extra>",
        )
    )
