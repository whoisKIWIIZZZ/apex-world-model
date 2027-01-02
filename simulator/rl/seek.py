"""看不见对手时怎么找：短期记忆和大转身的限制。只依赖标准库。"""

import math

from realtime_env import HZ, SEEK

LAP, REST = 360.0, 60.0  # 跟丢后最多转多少度；转满后每秒恢复多少度，恢复一半可再找


class Memory:
    """一名玩家的短期记忆：最后在画面里看到对手的方向，以及之后自己转了多少。

    只用自己的画面输出和自己的转动，不读对手坐标。
    """

    def __init__(self):
        self.world = self.start = None
        self.age, self.side = 0.0, 0.0
        self.spent, self.way, self.resting = 0.0, 0, False

    def allowed(self, seen):
        """此刻可选的大转身。看得见就不许转；看不见时最多朝一个方向转一圈，然后歇一会。"""
        if seen or self.resting:
            return [angle == 0 for angle in SEEK]
        return [angle * self.way >= 0 for angle in SEEK]

    def recall(self, yaw):
        """yaw 为已发出的朝向（度，左为正）。"""
        if self.start is None:
            self.start = yaw
        keep = 0.0 if self.world is None else math.exp(-self.age / 2)
        right = math.radians(yaw - (self.world or 0.0))
        turned = max(-2.0, min(2.0, (self.start - yaw) / 180))
        return [math.sin(right) * keep, math.cos(right) * keep, keep, turned, self.side]

    def note(self, seen, view, error, yaw, seek):
        """seek 只在作出决定的那一步传入非零值。"""
        if seen:
            self.world, self.age, self.start = view - error, 0.0, yaw
            self.spent, self.way, self.resting = 0.0, 0, False
        else:
            self.age += 1 / HZ
        if seek:
            self.side = math.copysign(1.0, seek)
            self.way = int(self.side)
            self.spent += abs(seek)
            self.resting = self.spent >= LAP
        elif self.resting:
            self.spent -= REST / HZ
            if self.spent <= LAP / 2:
                self.spent, self.way, self.resting = 0.0, 0, False
