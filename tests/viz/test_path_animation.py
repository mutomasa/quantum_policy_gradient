"""qrobot.viz.path_animation の単体テスト."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.env.grid_generator import GridLayout
from qrobot.viz.path_animation import build_path_animation


def _layout(size: int = 3) -> GridLayout:
    obstacles = np.zeros((size, size), dtype=bool)
    danger = np.zeros((size, size), dtype=bool)
    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=(size - 1, size - 1))


def test_build_path_animation_has_one_frame_per_position():
    positions = [(0, 0), (1, 0), (2, 0), (2, 1)]
    fig = build_path_animation(_layout(), positions)

    assert isinstance(fig, go.Figure)
    assert len(fig.frames) == len(positions)
    assert fig.frames[0].data[0].x == (positions[0][0],)
    assert fig.frames[-1].data[0].y == (positions[-1][1],)
