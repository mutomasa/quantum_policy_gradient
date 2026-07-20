"""グリッド世界の状態遷移を司る環境クラス."""

from __future__ import annotations

from dataclasses import dataclass

from qrobot.env.actions import ACTION_DELTAS, Action
from qrobot.env.grid_generator import GridLayout
from qrobot.env.reward import compute_reward


@dataclass(frozen=True)
class RobotState:
    """ロボットの内部状態."""

    x: int
    y: int
    battery: float
    steps: int


@dataclass(frozen=True)
class StepResult:
    """1ステップの遷移結果."""

    state: RobotState
    reward: float
    done: bool
    reason: str


class GridWorld:
    """障害物・危険区域を持つグリッド上のロボット移動環境."""

    def __init__(
        self,
        layout: GridLayout,
        battery_drain: float = 0.02,
        max_steps: int | None = None,
    ) -> None:
        self.layout = layout
        self.battery_drain = battery_drain
        self.max_steps = max_steps if max_steps is not None else layout.size * layout.size * 2
        self._state: RobotState | None = None

    @property
    def size(self) -> int:
        return self.layout.size

    def reset(self) -> RobotState:
        x, y = self.layout.start
        self._state = RobotState(x=x, y=y, battery=1.0, steps=0)
        return self._state

    def step(self, action: Action) -> StepResult:
        state = self._require_state()
        next_x, next_y, hit_wall = self._attempt_move(state, action)
        next_state = RobotState(
            x=next_x,
            y=next_y,
            battery=max(0.0, state.battery - self.battery_drain),
            steps=state.steps + 1,
        )
        result = compute_reward(
            layout=self.layout,
            state=next_state,
            hit_wall=hit_wall,
            max_steps=self.max_steps,
        )
        self._state = next_state
        return StepResult(state=next_state, reward=result.reward, done=result.done, reason=result.reason)

    def _attempt_move(self, state: RobotState, action: Action) -> tuple[int, int, bool]:
        dx, dy = ACTION_DELTAS[action]
        nx, ny = state.x + dx, state.y + dy
        if not self._in_bounds(nx, ny) or self.layout.obstacles[ny, nx]:
            return state.x, state.y, True
        return nx, ny, False

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def _require_state(self) -> RobotState:
        if self._state is None:
            raise RuntimeError("reset() を先に呼び出してください")
        return self._state
