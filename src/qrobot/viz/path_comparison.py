"""量子方策と古典方策の経路比較."""

from __future__ import annotations

import plotly.graph_objects as go

from qrobot.env.grid_generator import GridLayout
from qrobot.viz.colors import CLASSICAL_COLOR, QUANTUM_COLOR
from qrobot.viz.grid_base import build_grid_figure


def _add_path_trace(fig: go.Figure, positions: list[tuple[int, int]], name: str, color: str) -> None:
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=3),
            marker=dict(size=7, color=color),
            hovertemplate=f"{name} (%{{x}}, %{{y}})<extra></extra>",
        )
    )


def build_path_comparison(
    layout: GridLayout,
    quantum_positions: list[tuple[int, int]],
    classical_positions: list[tuple[int, int]],
) -> go.Figure:
    """同一グリッド上に量子方策・古典方策それぞれの経路を重ねて表示する."""
    fig = build_grid_figure(layout, title="経路比較: Quantum vs Classical")
    _add_path_trace(fig, quantum_positions, "Quantum", QUANTUM_COLOR)
    _add_path_trace(fig, classical_positions, "Classical", CLASSICAL_COLOR)
    return fig
