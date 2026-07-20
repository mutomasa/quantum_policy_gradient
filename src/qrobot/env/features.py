"""ロボット状態から量子/古典方策共通の特徴量ベクトルを抽出する."""

from __future__ import annotations

import math

import numpy as np

from qrobot.env.actions import ACTION_DELTAS, Action
from qrobot.env.grid_generator import GridLayout
from qrobot.env.grid_world import RobotState

FEATURE_NAMES = [
    "x",
    "y",
    "dx_goal",
    "dy_goal",
    "dist_goal",
    "obstacle_up",
    "obstacle_down",
    "obstacle_left",
    "obstacle_right",
    "battery",
    "danger_here",
]


def _normalize_coord(value: int, size: int) -> float:
    if size <= 1:
        return 0.0
    return (value / (size - 1)) * 2.0 - 1.0


def _goal_delta(layout: GridLayout, state: RobotState) -> tuple[float, float]:
    size = layout.size
    denom = max(size - 1, 1)
    dx = (layout.goal[0] - state.x) / denom
    dy = (layout.goal[1] - state.y) / denom
    return dx, dy


def _goal_distance(layout: GridLayout, state: RobotState) -> float:
    size = layout.size
    max_dist = math.sqrt(2) * max(size - 1, 1)
    dist = math.hypot(layout.goal[0] - state.x, layout.goal[1] - state.y)
    return dist / max_dist


def _is_obstacle_direction(layout: GridLayout, state: RobotState, action: Action) -> float:
    dx, dy = ACTION_DELTAS[action]
    nx, ny = state.x + dx, state.y + dy
    if not (0 <= nx < layout.size and 0 <= ny < layout.size):
        return 1.0
    return float(layout.obstacles[ny, nx])


def extract_features(layout: GridLayout, state: RobotState) -> np.ndarray:
    """ロボット状態を11次元の特徴量ベクトルに変換する."""
    x_norm = _normalize_coord(state.x, layout.size)
    y_norm = _normalize_coord(state.y, layout.size)
    dx, dy = _goal_delta(layout, state)
    dist = _goal_distance(layout, state)
    obstacles = [
        _is_obstacle_direction(layout, state, action)
        for action in (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT)
    ]
    danger_here = float(layout.danger[state.y, state.x])
    return np.array(
        [x_norm, y_norm, dx, dy, dist, *obstacles, state.battery, danger_here],
        dtype=np.float64,
    )
