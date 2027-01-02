"""小队交流：每人一张便签，只有队友能看到，每 0.5 秒改写一次，改写之间一直留着。

便签有两部分：
- 报点：自己在哪、剩多少血、有没有看见敌人、敌人在哪、多久以前看到的。相当于游戏里的标记和队友状态栏。
  敌人的方向来自自己画面的识别，认错就会报错；距离按准星射线打到的东西算，与游戏里打标记相同。
- 暗号：SLOT 个数字，含义不规定，由强化学习自己决定；更新时梯度从读的人传回写的人。

读到的内容只在原来的动作打分上加一个修正，初值为 0，所以旧存档接上后表现不变；没有队友时恒为 0。
"""

import math

import torch
from torch import nn

MATES, SLOT, FACTS = 2, 8, 11
EVERY = 0.5  # 多少秒改写一次


class Board:
    """一局里所有人的便签。只在采样时用，训练时用的是存下来的数值。"""

    def __init__(self, count):
        self.pings, self.count = [None] * count, count  # 每人最近一次报点：(x, y, 时间)

    def spot(self, i, rows, foes, bearing, now):
        """i 认为自己看见了敌人，在世界方向 bearing（度，左为正）上。"""
        x, y = rows[i]["pos"][:2]
        off = lambda j: abs((math.degrees(math.atan2(rows[j]["pos"][1] - y, rows[j]["pos"][0] - x)) - bearing + 180) % 360 - 180)
        near = min(foes, key=off, default=None)
        if near is not None and off(near) < 8:
            self.pings[i] = (*rows[near]["pos"][:2], now)
        else:  # 认错了：标记落在前方随便什么东西上
            a = math.radians(bearing)
            self.pings[i] = (x + 300 * math.cos(a), y + 300 * math.sin(a), now)

    def read(self, i, mates, rows, yaw, now):
        """i 看到的队友便签里的报点部分，都换算成以自己朝向为准的（右, 前）。返回 MATES × FACTS。"""
        a = math.radians(yaw)
        x, y = rows[i]["pos"][:2]
        turn = lambda p: ((p[0] - x) * math.sin(a) - (p[1] - y) * math.cos(a), (p[0] - x) * math.cos(a) + (p[1] - y) * math.sin(a))
        out = []
        for j in (*mates, *[None] * MATES)[:MATES]:
            if j is None:
                out.append([0.0] * FACTS)
                continue
            r = rows[j]
            right, front = turn(r["pos"])
            fact = [1.0, 1.0 - r["out"], r["left"] / 150, right / 500, front / 500]
            if ping := self.pings[j]:
                right, front = turn(ping)
                far = max(1.0, math.hypot(right, front))
                fact += [1.0, math.exp(-(now - ping[2])), right / far, front / far, math.log2(max(50, far) / 300) / 3, min(5.0, now - ping[2]) / 5]
            out.append(fact + [0.0] * (FACTS - len(fact)))
        return out


class Talk(nn.Module):
    def __init__(self, channels, outputs):
        super().__init__()
        self.say = nn.Sequential(nn.Linear(channels + FACTS, 64), nn.Tanh(), nn.Linear(64, SLOT), nn.Tanh())
        self.each = nn.Sequential(nn.Linear(FACTS + SLOT + 1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.out = nn.Linear(64, outputs)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def write(self, token, heard):
        """token 为自己画面里最像敌人那一格的特征，heard 为自己正看着的报点 (N, MATES, FACTS)。"""
        return self.say(torch.cat((token, heard.sum(1)), 1))

    def read(self, facts, slots, sight):
        """各动作打分的修正 (N, outputs)。sight (N, 1)：自己看不看得见敌人。"""
        here = facts[..., :1]
        x = self.each(torch.cat((facts, slots, sight[:, None].expand(-1, facts.shape[1], -1)), 2)) * here
        return self.out(x.sum(1)) * here.amax(1)
