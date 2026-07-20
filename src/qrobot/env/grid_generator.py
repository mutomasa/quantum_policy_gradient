"""グリッドレイアウト(障害物・危険区域・スタート/ゴール)の生成."""

from __future__ import annotations

from collections import deque

import numpy as np

Coord = tuple[int, int]


def generate_obstacle_mask(size: int, obstacle_rate: float, rng: np.random.Generator) -> np.ndarray:
    """障害物マスクをランダム生成する."""
    return rng.random((size, size)) < obstacle_rate


def generate_danger_mask(
    size: int, danger_rate: float, obstacles: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """危険区域マスクをランダム生成する(障害物セルは除外)."""
    danger = rng.random((size, size)) < danger_rate
    return danger & ~obstacles


def clear_cell(mask: np.ndarray, cell: Coord) -> np.ndarray:
    """指定セルをマスクから除外したコピーを返す."""
    x, y = cell
    cleared = mask.copy()
    cleared[y, x] = False
    return cleared


def is_reachable(obstacles: np.ndarray, start: Coord, goal: Coord) -> bool:
    """幅優先探索でstartからgoalへ到達可能か判定する."""
    size = obstacles.shape[0]
    visited = np.zeros_like(obstacles, dtype=bool)
    queue: deque[Coord] = deque([start])
    visited[start[1], start[0]] = True
    while queue:
        x, y = queue.popleft()
        if (x, y) == goal:
            return True
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size and not visited[ny, nx] and not obstacles[ny, nx]:
                visited[ny, nx] = True
                queue.append((nx, ny))
    return False


def carve_path(obstacles: np.ndarray, start: Coord, goal: Coord) -> np.ndarray:
    """startからgoalへのL字経路上の障害物を取り除く."""
    carved = obstacles.copy()
    x, y = start
    gx, gy = goal
    step_x = 1 if gx >= x else -1
    while x != gx:
        carved[y, x] = False
        x += step_x
    step_y = 1 if gy >= y else -1
    while y != gy:
        carved[y, x] = False
        y += step_y
    carved[gy, gx] = False
    return carved


def ensure_reachable(obstacles: np.ndarray, start: Coord, goal: Coord) -> np.ndarray:
    """到達可能性を保証する(不可能ならL字経路を切り開く)."""
    if is_reachable(obstacles, start, goal):
        return obstacles
    return carve_path(obstacles, start, goal)


class GridLayout:
    """1エピソード分のグリッド構成(サイズ・障害物・危険区域・開始/目標)."""

    def __init__(
        self,
        size: int,
        obstacles: np.ndarray,
        danger: np.ndarray,
        start: Coord,
        goal: Coord,
    ) -> None:
        self.size = size
        self.obstacles = obstacles
        self.danger = danger
        self.start = start
        self.goal = goal


def generate_layout(
    size: int,
    obstacle_rate: float,
    danger_rate: float,
    rng: np.random.Generator,
    start: Coord | None = None,
    goal: Coord | None = None,
) -> GridLayout:
    """グリッドレイアウトを生成する.

    startとgoalは既定でそれぞれ左上・右下の対角セルとする.
    """
    start = start or (0, 0)
    goal = goal or (size - 1, size - 1)

    obstacles = generate_obstacle_mask(size, obstacle_rate, rng)
    obstacles = clear_cell(obstacles, start)
    obstacles = clear_cell(obstacles, goal)
    obstacles = ensure_reachable(obstacles, start, goal)

    danger = generate_danger_mask(size, danger_rate, obstacles, rng)
    danger = clear_cell(danger, start)
    danger = clear_cell(danger, goal)

    return GridLayout(size=size, obstacles=obstacles, danger=danger, start=start, goal=goal)
