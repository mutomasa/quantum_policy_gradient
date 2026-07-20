"""qrobot.env.features の単体テスト."""

from __future__ import annotations

import numpy as np
import pytest

from qrobot.env.features import FEATURE_NAMES, extract_features
from qrobot.env.grid_generator import GridLayout
from qrobot.env.grid_world import RobotState


def _layout(size: int = 4, obstacles=None, danger=None, goal=None) -> GridLayout:
    obstacles = obstacles if obstacles is not None else np.zeros((size, size), dtype=bool)
    danger = danger if danger is not None else np.zeros((size, size), dtype=bool)
    goal = goal or (size - 1, size - 1)
    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=goal)


def test_extract_features_returns_vector_matching_feature_names():
    layout = _layout()
    state = RobotState(x=0, y=0, battery=1.0, steps=0)
    features = extract_features(layout, state)
    assert features.shape == (len(FEATURE_NAMES),)


def test_extract_features_zero_distance_and_battery_at_goal():
    size = 4
    layout = _layout(size)
    state = RobotState(x=size - 1, y=size - 1, battery=0.5, steps=3)
    features = extract_features(layout, state)
    assert features[FEATURE_NAMES.index("dist_goal")] == pytest.approx(0.0)
    assert features[FEATURE_NAMES.index("battery")] == pytest.approx(0.5)


def test_extract_features_detects_adjacent_obstacle():
    size = 3
    obstacles = np.zeros((size, size), dtype=bool)
    obstacles[0, 1] = True  # cell to the right of the start
    layout = _layout(size, obstacles=obstacles)
    state = RobotState(x=0, y=0, battery=1.0, steps=0)
    features = extract_features(layout, state)
    assert features[FEATURE_NAMES.index("obstacle_right")] == 1.0


def test_extract_features_treats_out_of_bounds_as_obstacle():
    layout = _layout()
    state = RobotState(x=0, y=0, battery=1.0, steps=0)
    features = extract_features(layout, state)
    assert features[FEATURE_NAMES.index("obstacle_left")] == 1.0
    assert features[FEATURE_NAMES.index("obstacle_up")] == 1.0


def test_extract_features_reports_danger_here_flag():
    size = 3
    danger = np.zeros((size, size), dtype=bool)
    danger[0, 0] = True
    layout = _layout(size, danger=danger)
    state = RobotState(x=0, y=0, battery=1.0, steps=0)
    features = extract_features(layout, state)
    assert features[FEATURE_NAMES.index("danger_here")] == 1.0
