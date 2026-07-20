"""qrobot.viz.path_comparison の単体テスト."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.env.grid_generator import GridLayout
from qrobot.viz.colors import CLASSICAL_COLOR, QUANTUM_COLOR
from qrobot.viz.path_comparison import build_path_comparison


def _layout(size: int = 3) -> GridLayout:
    obstacles = np.zeros((size, size), dtype=bool)
    danger = np.zeros((size, size), dtype=bool)
    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=(size - 1, size - 1))


def test_build_path_comparison_adds_one_trace_per_policy_with_distinct_colors():
    layout = _layout()
    quantum_path = [(0, 0), (1, 0), (2, 0)]
    classical_path = [(0, 0), (0, 1), (0, 2)]

    fig = build_path_comparison(layout, quantum_path, classical_path)

    path_traces = [trace for trace in fig.data if trace.name in ("Quantum", "Classical")]
    assert len(path_traces) == 2
    colors = {trace.name: trace.line.color for trace in path_traces}
    assert colors["Quantum"] == QUANTUM_COLOR
    assert colors["Classical"] == CLASSICAL_COLOR
    assert colors["Quantum"] != colors["Classical"]
