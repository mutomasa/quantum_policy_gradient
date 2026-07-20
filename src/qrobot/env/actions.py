"""ロボットの行動定義."""

from enum import IntEnum


class Action(IntEnum):
    """ロボットが取りうる4方向の行動."""

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


ACTION_DELTAS: dict[Action, tuple[int, int]] = {
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}

ACTION_LABELS: dict[Action, str] = {
    Action.UP: "上",
    Action.DOWN: "下",
    Action.LEFT: "左",
    Action.RIGHT: "右",
}
