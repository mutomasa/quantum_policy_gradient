"""qrobot.viz.expectation_curve の単体テスト."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from qrobot.viz.expectation_curve import build_expectation_curve


def test_build_expectation_curve_adds_one_line_per_qubit():
    mean_expectations = [np.array([0.1, -0.2, 0.3]), np.array([0.2, -0.1, 0.25])]
    fig = build_expectation_curve(mean_expectations)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 3
    assert [trace.name for trace in fig.data] == ["qubit 0", "qubit 1", "qubit 2"]


def test_build_expectation_curve_handles_empty_input():
    fig = build_expectation_curve([])
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0
