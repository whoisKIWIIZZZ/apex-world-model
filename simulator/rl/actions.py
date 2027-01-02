import os

# 四个独立动作头，可在任意移动方向上同时转身、抬枪和开火。
MOVES = (
    (),
    ("forward",),
    ("left",),
    ("back",),
    ("right",),
    ("forward", "left"),
    ("forward", "right"),
    ("back", "left"),
    ("back", "right"),
    ("forward", "sprint"),
    ("jump",),
    ("crouch",),
)
# 身法：横移时跳或蹲、滑铲（先冲刺再蹲）。只能接在后面，旧存档按前 12 项对应
AGILE = (("left", "jump"), ("right", "jump"), ("left", "crouch"), ("right", "crouch"), ("forward", "sprint", "crouch"))
if os.environ.get("R5C_AGILE") == "1":
    MOVES += AGILE
DX = (0, -56, 56, -210, 210, -640, 640, -1280, 1280)
DY = (0, -40, 40, -160, 160, -420, 420)
TRIGGERS = ("interact", "attack", "reload", None)
ACTIONS = (MOVES, DX, DY, TRIGGERS)
DEADLINE = 8.0
HORIZON = 64
