"""qrobot.env.grid_world の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.env.actions import Action
from qrobot.env.grid_generator import GridLayout
from qrobot.env.grid_world import GridWorld


def _open_layout(size: int = 3, goal=(2, 2)) -> GridLayout:
    obstacles = np.zeros((size, size), dtype=bool)
    danger = np.zeros((size, size), dtype=bool)
    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=(0, 0), goal=goal)


def test_reset_places_robot_at_start_with_full_battery():
    world = GridWorld(layout=_open_layout())
    state = world.reset()
    assert (state.x, state.y) == (0, 0)
    assert state.battery == 1.0
    assert state.steps == 0


def test_step_moves_into_open_cell():
    world = GridWorld(layout=_open_layout(), battery_drain=0.0, max_steps=10)
    world.reset()
    result = world.step(Action.RIGHT)
    assert (result.state.x, result.state.y) == (1, 0)
    assert result.reason == "step"
    assert not result.done


def test_step_bounces_off_obstacle():
    layout = _open_layout()
    layout.obstacles[0, 1] = True  # blocks the cell to the right of the start
    world = GridWorld(layout=layout, battery_drain=0.0, max_steps=10)
    world.reset()
    result = world.step(Action.RIGHT)
    assert (result.state.x, result.state.y) == (0, 0)
    assert result.reason == "wall"


def test_step_bounces_off_grid_boundary():
    world = GridWorld(layout=_open_layout(), battery_drain=0.0, max_steps=10)
    world.reset()
    result = world.step(Action.UP)
    assert (result.state.x, result.state.y) == (0, 0)
    assert result.reason == "wall"


def test_step_reaching_goal_ends_episode_with_goal_reward():
    world = GridWorld(layout=_open_layout(size=2, goal=(1, 0)), battery_drain=0.0, max_steps=10)
    world.reset()
    result = world.step(Action.RIGHT)
    assert result.reward == 10.0
    assert result.done
    assert result.reason == "goal"


def test_step_depletes_battery_and_ends_episode():
    world = GridWorld(layout=_open_layout(), battery_drain=1.5, max_steps=10)
    world.reset()
    result = world.step(Action.RIGHT)
    assert result.state.battery == 0.0
    assert result.done
    assert result.reason == "battery_depleted"


def test_step_times_out_when_max_steps_reached():
    world = GridWorld(layout=_open_layout(), battery_drain=0.0, max_steps=1)
    world.reset()
    result = world.step(Action.RIGHT)
    assert result.done
    assert result.reason.endswith("_timeout")
