"""障害物・危険区域・ゴールのヒートマップ表示."""

from __future__ import annotations

import plotly.graph_objects as go

from qrobot.env.grid_generator import GridLayout
from qrobot.viz.grid_base import build_grid_figure


def build_grid_heatmap(layout: GridLayout) -> go.Figure:
    """グリッドレイアウト(障害物・危険区域・スタート/ゴール)を静的に可視化する."""
    return build_grid_figure(layout, title="グリッド構成(障害物・危険区域)")
