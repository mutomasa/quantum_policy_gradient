"""qrobot.viz.reward_curve の単体テスト."""

from __future__ import annotations

import plotly.graph_objects as go

from qrobot.viz.reward_curve import build_reward_curve


def test_build_reward_curve_adds_raw_and_smoothed_trace_per_series():
    rewards = {"quantum": [float(i) for i in range(20)], "classical": [float(-i) for i in range(20)]}
    fig = build_reward_curve(rewards)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 4  # 各系列につき生データ+移動平均の2本

    named_traces = [trace for trace in fig.data if trace.showlegend is not False]
    assert {trace.name for trace in named_traces} == {"quantum", "classical"}
