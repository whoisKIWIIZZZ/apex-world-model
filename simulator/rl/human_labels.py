"""把服务端每秒 20 次的状态换成真人每一刻的动作标签。只依赖标准库。

真人的键鼠没有录，动作由结果反推：视角变化 → 转动，位移 → 走位，弹匣 → 开火和换弹，开镜程度 → 开镜。
"""

import bisect
import math

from actions import ACTIONS

MOVES = {m: k for k, m in enumerate(ACTIONS[0])}
KEYS = {m: k for k, m in enumerate(ACTIONS[3])}
STILL, RUN = 40.0, 230.0  # 每秒多少单位以下算没动，以上算冲刺
RELOAD = (1.9, 1.5)  # 弹匣补满前这段时间内按下了换弹
WAYS = ("forward",), ("forward", "left"), ("left",), ("back", "left"), ("back",), ("back", "right"), ("right",), ("forward", "right")


def wrap(a):
    return (a + 180) % 360 - 180


class Person:
    """一名玩家在一回合里的状态，按服务端时间查询。"""

    def __init__(self, states):
        rows = {s["time"]: s for s in states}  # 同一时钟可能读到两次
        self.rows = [rows[t] for t in sorted(rows)]
        self.times = [s["time"] for s in self.rows]
        self.yaw = [self.rows[0]["angles"][1]]
        for a, b in zip(self.rows, self.rows[1:]):
            self.yaw.append(self.yaw[-1] + wrap(b["angles"][1] - a["angles"][1]))

    def mix(self, t, values):
        k = min(max(bisect.bisect_right(self.times, t), 1), len(self.times) - 1)
        a, b = self.times[k - 1], self.times[k]
        w = min(1.0, max(0.0, (t - a) / (b - a)))
        return values[k - 1] + w * (values[k] - values[k - 1])

    def view(self, t):
        return self.mix(t, [s["angles"][0] for s in self.rows]), self.mix(t, self.yaw)

    def spot(self, t):
        return tuple(self.mix(t, [s["pos"][n] for s in self.rows]) for n in range(3))

    def at(self, t):
        return self.rows[max(0, bisect.bisect_right(self.times, t) - 1)]

    def turn(self, t, span=0.05):
        """此后每 1/60 秒转多少度：(右, 下)。"""
        (p, y), (q, z) = self.view(t), self.view(t + span)
        return (y - z) / span / 60, (q - p) / span / 60

    def move(self, t, span=0.3):
        a, b = self.spot(t), self.spot(t + span)
        later = self.at(t + span / 2)
        if (b[2] - a[2]) / span > 60:
            return MOVES[("jump",)]
        if later["eye"][2] - later["pos"][2] < 45:
            return MOVES[("crouch",)]
        x, y = (b[0] - a[0]) / span, (b[1] - a[1]) / span
        speed = math.hypot(x, y)
        if speed < STILL:
            return MOVES[()]
        way = wrap(math.degrees(math.atan2(y, x)) - self.view(t)[1])
        keys = WAYS[round(way / 45) % 8]
        return MOVES[("forward", "sprint")] if keys == ("forward",) and speed > RUN else MOVES[keys]

    def key(self, t):
        if 0 < self.at(t)["clip"] - self.at(t + 0.12)["clip"] < 8:
            return KEYS["attack"]
        for a, b in zip(self.rows, self.rows[1:]):
            if 0 <= a["clip"] < b["clip"] and b["time"] - RELOAD[0] <= t <= b["time"] - RELOAD[1]:
                return KEYS["reload"]
        return KEYS[None]

    def aims(self, t):
        return int(self.at(t + 0.1)["zoom"] > 0.5)
