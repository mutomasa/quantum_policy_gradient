"""qrobot.viz.grid_heatmap の単体テスト."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.env.grid_generator import GridLayout
from qrobot.viz.grid_heatmap import build_grid_heatmap


def _layout(size: int = 4) -> GridLayout:
    obstacles = np.zeros((size, size), dtype=bool)
    obstacles[1, 1] = True
    danger = np.zeros((size, size), dtype=bool)
    danger[2, 2] = True
    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=(size - 1, size - 1))


def test_build_grid_heatmap_returns_figure_with_heatmap_and_markers():
    fig = build_grid_heatmap(_layout())
    assert isinstance(fig, go.Figure)
    trace_types = [trace.type for trace in fig.data]
    assert "heatmap" in trace_types
    assert trace_types.count("scatter") == 2  # スタート・ゴール
