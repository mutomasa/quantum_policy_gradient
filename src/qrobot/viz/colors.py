"""可視化で使う共通カラーパレット(dataviz skillの検証済み配色に準拠)."""

from __future__ import annotations

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#898781"

# 固定順の8色カテゴリカルパレット。連続する色同士の隣接ΔEが検証済みのため、
# 割り当てはこの順序を保ったまま先頭から使うこと(並べ替え・循環しない)。
CATEGORICAL_SLOTS = [
    "#2a78d6",  # 1: blue
    "#008300",  # 2: green
    "#e87ba4",  # 3: magenta
    "#eda100",  # 4: yellow
    "#1baf7a",  # 5: aqua
    "#eb6834",  # 6: orange
    "#4a3aa7",  # 7: violet
    "#e34948",  # 8: red
]

QUANTUM_COLOR = CATEGORICAL_SLOTS[0]
CLASSICAL_COLOR = CATEGORICAL_SLOTS[1]
START_COLOR = CATEGORICAL_SLOTS[3]

OBSTACLE_COLOR = "#52514e"
DANGER_COLOR = "#d03b3b"
GOAL_COLOR = "#0ca30c"
FREE_CELL_COLOR = SURFACE

# 単一色相(blue)の連続(sequential)ランプ。確信度・磁場強度など大小関係の表現に使う。
SEQUENTIAL_BLUE = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]
