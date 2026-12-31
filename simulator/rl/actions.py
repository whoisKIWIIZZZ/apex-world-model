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
DX = (0, -56, 56, -210, 210, -640, 640, -1280, 1280)
DY = (0, -40, 40, -160, 160, -420, 420)
TRIGGERS = ("interact", "attack", "reload", None)
ACTIONS = (MOVES, DX, DY, TRIGGERS)
DEADLINE = 8.0
HORIZON = 64
