"""整图里怎么走到对手那里。

老师是服务端的导航网格：它给出绕开玻璃和墙的路线（RL_Way），只用来算标签和奖励，策略看不到。
策略多知道的是自己的位置、朝向、从出生到现在走了多远、刚才有没有走动，相当于小地图。
输出是加在动作打分上的修正，只在整图阶段、眼前没有敌人时起作用，交火时恒为 0。
"""

import math

import torch
from torch import nn

PLACE = 13
SPAN = 0.7  # 用多久以前的位置判断有没有走动（秒）
# 各类枪适合打多近：看得见对手而比这远时，走近加分
REACH = {"霰弹枪": 150.0, "手枪冲锋枪": 300.0, "步枪机枪": 700.0, "狙击枪": 1500.0}


def place(row, start, before, yaw, clear, t):
    """一名玩家此刻的处境。start、before 为出生时和 SPAN 秒前的状态，yaw 为朝向（度）；clear：眼前没有敌人。"""
    if not clear:
        return [0.0] * PLACE
    (x, y, z), a = row["pos"], math.radians(yaw)
    moved = math.dist(row["pos"], before["pos"]) / max(0.05, row["time"] - before["time"])
    return [
        1.0, x / 3500, (y - 2400) / 2500, z / 400, math.sin(a), math.cos(a), start["pos"][0] / 3500, (start["pos"][1] - 2400) / 2500,
        (x - start["pos"][0]) / 6000, (y - start["pos"][1]) / 3000, min(1.5, moved / 200), float(moved < 30 and row["time"] - start["time"] > SPAN), t / 45,
    ]  # fmt: skip


def near(values, want):
    return min(range(len(values)), key=lambda k: abs(values[k] - want))


def lesson(row, view, stuck, moves, turns, seeks, gain=0.6):
    """老师此刻会怎么做：(移动, 水平, 垂直, 扳机, 开镜, 大转身)。view 为这帧的（俯仰, 水平）。没有路线时为 None。"""
    if not row.get("way"):
        return None
    x, y = (row["way"][k] - row["pos"][k] for k in (0, 1))
    right = (view[1] - math.degrees(math.atan2(y, x)) + 180) % 360 - 180
    if stuck:  # 卡住了：斜着蹭出去
        move = moves.index(("forward", "right") if right > 0 else ("forward", "left"))
    else:
        move = moves.index(("forward", "sprint") if abs(right) < 45 else ("forward",))
    turn = near(seeks, right) if abs(right) > 20 else 0
    return move, near(turns[0], 0 if turn else gain * right), near(turns[1], -gain * view[0]), 2 if row["clip"] == 0 else 3, 0, turn


def approach(old, new, foes, kind):
    """自己朝最近的对手走近了多少单位（走远为负）；已经近到适合这把枪就不再算。foes 为看得见的对手的位置。"""
    if not foes:
        return 0.0
    spot = min(foes, key=lambda p: math.dist(new["pos"], p))
    return max(REACH[kind], math.dist(old["pos"], spot)) - max(REACH[kind], math.dist(new["pos"], spot))


class Trail(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(PLACE + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, outputs))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, at):
        """at (N, PLACE)；第 0 列为 0 时输出恒为 0。坐标另加几个细一级的波形，否则分不清拐角。"""
        fine = torch.cat([f(at[:, 1:3] * k * math.pi) for k in (1, 2, 4, 8) for f in (torch.sin, torch.cos)], 1)
        return self.net(torch.cat((at, fine), 1)) * at[:, :1]
