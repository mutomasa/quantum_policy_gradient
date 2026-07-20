"""qrobot.env.reward の単体テスト."""

from __future__ import annotations

import numpy as np
import pytest

from qrobot.env.grid_generator import GridLayout
from qrobot.env.grid_world import RobotState
from qrobot.env.reward import (
    BATTERY_DEPLETED_PENALTY,
    DANGER_PENALTY,
    GOAL_REWARD,
    STEP_COST,
    WALL_PENALTY,
    compute_reward,
)


def _layout(size: int = 3, obstacles=None, danger=None, goal=(2, 2)) -> GridLayout:
    obstacles = obstacles if obstacles is not None else np.zeros((size, size), dtype=bool)
    danger = danger if danger is not None else np.zeros((size, size), dtype=bool)
    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=goal)


def test_goal_reached_gives_goal_reward_and_ends_episode():
    layout = _layout(goal=(1, 1))
    state = RobotState(x=1, y=1, battery=0.8, steps=5)
    result = compute_reward(layout, state, hit_wall=False, max_steps=100)
    assert result.reward == GOAL_REWARD
    assert result.done
    assert result.reason == "goal"


def test_battery_depleted_ends_episode_even_before_max_steps():
    layout = _layout()
    state = RobotState(x=0, y=1, battery=0.0, steps=5)
    result = compute_reward(layout, state, hit_wall=False, max_steps=100)
    assert result.reward == BATTERY_DEPLETED_PENALTY
    assert result.done
    assert result.reason == "battery_depleted"


def test_wall_hit_applies_wall_penalty_on_top_of_step_cost():
    layout = _layout()
    state = RobotState(x=0, y=0, battery=1.0, steps=1)
    result = compute_reward(layout, state, hit_wall=True, max_steps=100)
    assert result.reward == pytest.approx(STEP_COST + WALL_PENALTY)
    assert result.reason == "wall"
    assert not result.done


def test_danger_zone_applies_danger_penalty_on_top_of_step_cost():
    danger = np.zeros((3, 3), dtype=bool)
    danger[1, 0] = True
    layout = _layout(danger=danger)
    state = RobotState(x=0, y=1, battery=1.0, steps=1)
    result = compute_reward(layout, state, hit_wall=False, max_steps=100)
    assert result.reward == pytest.approx(STEP_COST + DANGER_PENALTY)
    assert result.reason == "danger"


def test_normal_step_only_incurs_step_cost():
    layout = _layout()
    state = RobotState(x=0, y=1, battery=1.0, steps=1)
    result = compute_reward(layout, state, hit_wall=False, max_steps=100)
    assert result.reward == pytest.approx(STEP_COST)
    assert result.reason == "step"
    assert not result.done


def test_timeout_appends_timeout_suffix_to_reason():
    layout = _layout()
    state = RobotState(x=0, y=1, battery=1.0, steps=10)
    result = compute_reward(layout, state, hit_wall=False, max_steps=10)
    assert result.done
    assert result.reason == "step_timeout"
