"""ロボットの移動アニメーション."""

from __future__ import annotations

import plotly.graph_objects as go

from qrobot.env.grid_generator import GridLayout
from qrobot.viz.colors import QUANTUM_COLOR
from qrobot.viz.grid_base import build_grid_figure


def _play_pause_buttons() -> list[dict]:
    return [
        dict(
            type="buttons",
            showactive=False,
            x=1.0,
            xanchor="right",
            y=1.15,
            yanchor="top",
            buttons=[
                dict(
                    label="再生",
                    method="animate",
                    args=[None, dict(frame=dict(duration=300, redraw=True), fromcurrent=True)],
                ),
                dict(
                    label="停止",
                    method="animate",
                    args=[[None], dict(mode="immediate")],
                ),
            ],
        )
    ]


def _step_slider(n_steps: int) -> list[dict]:
    return [
        dict(
            x=0.1,
            len=0.9,
            steps=[
                dict(
                    method="animate",
                    args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True))],
                    label=str(i),
                )
                for i in range(n_steps)
            ],
        )
    ]


def build_path_animation(
    layout: GridLayout,
    positions: list[tuple[int, int]],
    robot_color: str = QUANTUM_COLOR,
    title: str = "ロボットの移動アニメーション",
) -> go.Figure:
    """positionsで与えられた軌跡に沿ってロボットが移動するアニメーションを構築する."""
    fig = build_grid_figure(layout, title=title)
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color=robot_color, width=2, dash="dot"),
            opacity=0.5,
            name="軌跡",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[xs[0]],
            y=[ys[0]],
            mode="markers",
            marker=dict(size=18, color=robot_color, symbol="circle", line=dict(width=2, color="#ffffff")),
            name="ロボット",
        )
    )

    robot_trace_index = len(fig.data) - 1
    fig.frames = [
        go.Frame(data=[go.Scatter(x=[xs[i]], y=[ys[i]])], traces=[robot_trace_index], name=str(i))
        for i in range(len(xs))
    ]
    fig.update_layout(
        updatemenus=_play_pause_buttons(),
        sliders=_step_slider(len(xs)),
        margin=dict(l=10, r=10, t=70, b=10),
    )
    return fig
