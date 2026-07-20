"""報酬関数."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from qrobot.env.grid_generator import GridLayout
    from qrobot.env.grid_world import RobotState

GOAL_REWARD = 10.0
WALL_PENALTY = -1.0
DANGER_PENALTY = -5.0
BATTERY_DEPLETED_PENALTY = -5.0
STEP_COST = -0.05


class RewardResult(NamedTuple):
    reward: float
    done: bool
    reason: str


def _at_goal(layout: "GridLayout", state: "RobotState") -> bool:
    return (state.x, state.y) == layout.goal


def _battery_depleted(state: "RobotState") -> bool:
    return state.battery <= 0.0


def _timed_out(state: "RobotState", max_steps: int) -> bool:
    return state.steps >= max_steps


def compute_reward(
    layout: "GridLayout",
    state: "RobotState",
    hit_wall: bool,
    max_steps: int,
) -> RewardResult:
    """1ステップ後の状態から報酬・終了判定・理由を計算する."""
    if _at_goal(layout, state):
        return RewardResult(GOAL_REWARD, True, "goal")
    if _battery_depleted(state):
        return RewardResult(BATTERY_DEPLETED_PENALTY, True, "battery_depleted")

    reward = STEP_COST
    reason = "step"
    if hit_wall:
        reward += WALL_PENALTY
        reason = "wall"
    elif layout.danger[state.y, state.x]:
        reward += DANGER_PENALTY
        reason = "danger"

    done = _timed_out(state, max_steps)
    if done:
        reason = f"{reason}_timeout"
    return RewardResult(reward, done, reason)
