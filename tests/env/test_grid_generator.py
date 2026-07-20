"""qrobot.env.grid_generator の単体テスト."""

from __future__ import annotations

import numpy as np

from qrobot.env.grid_generator import (
    carve_path,
    clear_cell,
    ensure_reachable,
    generate_danger_mask,
    generate_layout,
    generate_obstacle_mask,
    is_reachable,
)


def test_generate_obstacle_mask_rate_zero_is_all_open():
    rng = np.random.default_rng(0)
    mask = generate_obstacle_mask(5, 0.0, rng)
    assert mask.shape == (5, 5)
    assert not mask.any()


def test_generate_obstacle_mask_rate_one_is_all_blocked():
    rng = np.random.default_rng(0)
    mask = generate_obstacle_mask(4, 1.0, rng)
    assert mask.all()


def test_generate_danger_mask_excludes_obstacle_cells():
    rng = np.random.default_rng(1)
    obstacles = np.zeros((4, 4), dtype=bool)
    obstacles[1, 1] = True
    danger = generate_danger_mask(4, 1.0, obstacles, rng)
    assert not danger[1, 1]
    assert danger[~obstacles].all()


def test_clear_cell_returns_modified_copy():
    mask = np.ones((2, 2), dtype=bool)
    cleared = clear_cell(mask, (1, 0))
    assert not cleared[0, 1]
    assert mask[0, 1]


def test_is_reachable_true_on_open_grid():
    obstacles = np.zeros((3, 3), dtype=bool)
    assert is_reachable(obstacles, (0, 0), (2, 2))


def test_is_reachable_false_when_column_blocked():
    obstacles = np.zeros((3, 3), dtype=bool)
    obstacles[:, 1] = True
    assert not is_reachable(obstacles, (0, 0), (2, 2))


def test_carve_path_makes_goal_reachable():
    obstacles = np.ones((3, 3), dtype=bool)
    carved = carve_path(obstacles, (0, 0), (2, 2))
    assert is_reachable(carved, (0, 0), (2, 2))


def test_ensure_reachable_carves_when_blocked():
    obstacles = np.ones((3, 3), dtype=bool)
    obstacles[0, 0] = False
    result = ensure_reachable(obstacles, (0, 0), (2, 2))
    assert is_reachable(result, (0, 0), (2, 2))


def test_ensure_reachable_noop_when_already_open():
    obstacles = np.zeros((3, 3), dtype=bool)
    result = ensure_reachable(obstacles, (0, 0), (2, 2))
    assert result is obstacles


def test_generate_layout_keeps_start_and_goal_clear_and_reachable():
    rng = np.random.default_rng(42)
    layout = generate_layout(size=6, obstacle_rate=0.4, danger_rate=0.2, rng=rng)
    assert not layout.obstacles[layout.start[1], layout.start[0]]
    assert not layout.obstacles[layout.goal[1], layout.goal[0]]
    assert not layout.danger[layout.start[1], layout.start[0]]
    assert not layout.danger[layout.goal[1], layout.goal[0]]
    assert is_reachable(layout.obstacles, layout.start, layout.goal)


def test_generate_layout_defaults_to_diagonal_start_and_goal():
    rng = np.random.default_rng(0)
    layout = generate_layout(size=5, obstacle_rate=0.1, danger_rate=0.1, rng=rng)
    assert layout.start == (0, 0)
    assert layout.goal == (4, 4)
