"""qrobot.env.actions の単体テスト."""

from qrobot.env.actions import ACTION_DELTAS, ACTION_LABELS, Action


def test_action_deltas_match_direction_definitions():
    assert ACTION_DELTAS[Action.UP] == (0, -1)
    assert ACTION_DELTAS[Action.DOWN] == (0, 1)
    assert ACTION_DELTAS[Action.LEFT] == (-1, 0)
    assert ACTION_DELTAS[Action.RIGHT] == (1, 0)


def test_every_action_has_delta_and_label():
    for action in Action:
        assert action in ACTION_DELTAS
        assert action in ACTION_LABELS
