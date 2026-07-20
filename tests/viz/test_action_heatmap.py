"""qrobot.viz.action_heatmap の単体テスト."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.classical.policy import ClassicalPolicy
from qrobot.env.features import FEATURE_NAMES
from qrobot.env.grid_generator import GridLayout
from qrobot.viz.action_heatmap import build_action_probability_heatmap


def _layout(size: int = 3) -> GridLayout:
    obstacles = np.zeros((size, size), dtype=bool)
    obstacles[0, 1] = True
    danger = np.zeros((size, size), dtype=bool)
    danger[1, 0] = True
    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=(size - 1, size - 1))


def test_build_action_probability_heatmap_skips_obstacle_cells():
    layout = _layout()
    policy = ClassicalPolicy(n_features=len(FEATURE_NAMES), hidden_dim=4)
    rng = np.random.default_rng(0)
    theta = policy.init_params(rng)

    fig = build_action_probability_heatmap(layout, policy, theta)

    assert isinstance(fig, go.Figure)
    heatmap = next(trace for trace in fig.data if trace.type == "heatmap")
    z = np.array(heatmap.z, dtype=float)
    assert np.isnan(z[0, 1])  # 障害物セルは確信度を持たない
    assert not np.isnan(z[0, 0])  # スタートセルは値を持つ
