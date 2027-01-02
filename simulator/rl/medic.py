"""什么时候打药：每 0.5 秒给“打药 / 不打”打分的小网络（双 Q 学习，只用 CPU）。

大电约 5.3 秒、医疗箱约 8.2 秒，期间不能开火，开火或放弃就白打。
开始打就默认打完，只有看见敌人或刚挨打时才重新决定要不要放弃；中间的收益都记在开始打的那次决定上，否则回报太远学不会。输入都是自己 HUD 上有的，加上画面里是否看见敌人。
单独练打药时先学会按键；实战里再学“看见人时别打药”。
"""

import copy
from collections import deque

import numpy as np
import torch
from torch import nn

TICK = 0.5
BATTERY_TIME, KIT_TIME = 5.3, 8.2
SIZE = 9
GAMMA = 0.97
SETTLE = 1.0  # 打完一个要等这么久，收尾动作里按下一个不认
AILING = 0.1  # 每 0.5 秒、每缺 50 点血或盾的代价；没有它，“等一会再打”几乎不吃亏，学出来很犹豫


def remedy(r):
    """现在打药会用哪种：盾缺一半以上先打电，否则缺血打医疗箱；没得打为 None。"""
    if r["shield"] <= 25 and r["batteries"]:
        return "battery"
    if r["health"] <= 75 and r["kits"]:
        return "kit"
    return "battery" if r["shield"] < 50 and r["batteries"] else None


def view(r, sight, unseen, unhurt, progress, kind):
    """一名玩家此刻的输入。unseen / unhurt：多少秒没看见敌人、没挨打。"""
    return [
        r["health"] / 100, r["shield"] / 50, min(2, r["batteries"]) / 2, min(2, r["kits"]) / 2,
        float(sight), min(unseen, 5) / 5, min(unhurt, 5) / 5, progress, float(kind == "kit"),
    ]  # fmt: skip


PRESS = dict(battery="battery", kit="kit")  # duel_env.KEYS 里的名字；放弃时切回武器


class Patient:
    """一名玩家的打药过程：记录正在打什么、打了多久，并把经历交给 Medic。"""

    def __init__(self, medic):
        self.medic, self.kind, self.began, self.count = medic, None, 0.0, 0
        self.last, self.unseen, self.unhurt, self.before = None, 5.0, 5.0, None
        self.owed, self.waited = 0.0, 0
        self.used = self.dropped = 0
        self.free = -1e9  # 这之前不按下一个

    def tick(self, r, sight, now):
        """每 TICK 秒一次，返回要按的键（没有为 None）。now 为秒。"""
        self.unseen = 0.0 if sight else self.unseen + TICK
        was, self.before = self.before, r
        gain = 0.0
        if was:
            self.unhurt = 0.0 if r["taken"] > was["taken"] else self.unhurt + TICK
            healed = (r["health"] + r["shield"] + r["taken"]) - (was["health"] + was["shield"] + was["taken"])
            gain = (max(0, healed) + r["dealt"] - was["dealt"] - r["taken"] + was["taken"]) / 50
            gain -= AILING * (150 - r["health"] - r["shield"]) / 50
        key = None
        if self.kind:
            done = r["batteries" if self.kind == "battery" else "kits"] < self.count
            limit = BATTERY_TIME if self.kind == "battery" else KIT_TIME
            if done or now - self.began > limit + 1.5:
                self.used += done
                self.free = now + SETTLE
                self.kind = None
        self.owed, self.waited = self.owed + gain, self.waited + 1
        if self.kind and self.unseen > 0 and self.unhurt >= 1 or now < self.free:
            return None
        kind = self.kind or remedy(r)
        state = kind and view(r, sight, self.unseen, self.unhurt, (now - self.began) / 10 if self.kind else 0.0, kind)
        if self.last:
            self.medic.keep(*self.last, self.owed, state, self.waited)
            self.last = None
        self.owed, self.waited = 0.0, 0
        if not kind:
            return None
        act = self.medic.decide(state)
        self.last = (state, act)
        if act and not self.kind:
            self.kind, self.began, self.count = kind, now, r["batteries" if kind == "battery" else "kits"]
            key = PRESS[kind]
        elif self.kind and not act:
            self.kind, key = None, "holster"
            self.dropped += 1
        return key

    def close(self, reward):
        """回合结束，reward 为胜负。"""
        if self.last:
            self.medic.keep(*self.last, self.owed + reward, None)
            self.last = None


class Medic:
    def __init__(self, seed=0):
        self.net = nn.Sequential(nn.Linear(SIZE, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
        self.slow = copy.deepcopy(self.net)
        self.tune = torch.optim.Adam(self.net.parameters(), 1e-3)
        self.memory, self.rng, self.count = deque(maxlen=30000), np.random.default_rng(seed), 0

    @property
    def chance(self):
        """随便试的概率。"""
        return max(0.02, 0.2 * 0.5 ** (self.count / 3000))

    @torch.no_grad()
    def decide(self, state):
        """是否打药（或继续打）。"""
        if self.rng.random() < self.chance:
            return bool(self.rng.random() < 0.5)
        q = self.net(torch.tensor(state, dtype=torch.float32))
        return bool(q[1] > q[0])

    def keep(self, state, act, reward, after, waited=1):
        """after 为 None 表示回合结束或没有药可打了；waited 为隔了多少个 TICK。"""
        self.memory.append((state, int(act), reward, after or [0.0] * SIZE, GAMMA**waited if after else 0.0))
        self.count += 1

    def learn(self, steps=40):
        if len(self.memory) < 64:
            return None
        for _ in range(steps):
            rows = [self.memory[k] for k in self.rng.integers(len(self.memory), size=256)]
            s, a, r, n, more = (torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*rows))
            with torch.no_grad():
                best = self.net(n).argmax(1, keepdim=True)
                goal = r + more * self.slow(n).gather(1, best)[:, 0]
            loss = nn.functional.smooth_l1_loss(self.net(s).gather(1, a.long()[:, None])[:, 0], goal)
            self.tune.zero_grad()
            loss.backward()
            self.tune.step()
            with torch.no_grad():
                for p, q in zip(self.slow.parameters(), self.net.parameters()):
                    p.lerp_(q, 0.02)
        return loss.item()

    def rehearse(self, rounds=2400, study=True):
        """进游戏前先在小模拟里练：药效和耗时用实测值。看得见敌人时每 0.5 秒挨 12 点，不打药能还手同样多。

        study 为假时只攒经历不学：载入存档后用它垫底，否则进游戏后只学几十条新经历，会把学过的忘掉。
        """
        for k in range(rounds):
            p, t = Patient(self), 0.0
            r = dict(health=int(self.rng.choice((100, 100, 70, 40, 20))), shield=int(self.rng.choice((50, 25, 0, 0))), taken=0, dealt=0)
            r.update(batteries=int(self.rng.integers(0, 3)), kits=int(self.rng.integers(0, 3)))
            arrive, leave = (self.rng.uniform(0, 16, 2) if self.rng.random() < 0.6 else (99, 99))  # 敌人何时出现、出现多久
            while t < 16 and r["health"] > 0:
                sight = arrive <= t < arrive + leave
                p.tick(r, sight, t)
                r, t = dict(r), t + TICK
                if p.kind and t - p.began >= (BATTERY_TIME if p.kind == "battery" else KIT_TIME):
                    r.update(dict(shield=50, batteries=p.count - 1) if p.kind == "battery" else dict(health=100, kits=p.count - 1))
                if sight:
                    r["dealt"] += 0 if p.kind else 12
                    block = min(12, r["shield"])
                    r.update(taken=r["taken"] + 12, shield=r["shield"] - block, health=r["health"] - 12 + block)
            p.close(0.0 if r["health"] > 0 else -2.0)
            if study and k % 2:
                self.learn(20)
        self.count = 9000  # 进游戏后少随便试

    def restore(self, path):
        self.net.load_state_dict(torch.load(path, weights_only=True))
        self.slow.load_state_dict(self.net.state_dict())
        self.count = 3000
        self.rehearse(800, study=False)  # 结束时把 count 设为 9000

    def table(self):
        """几种典型情形下的选择，便于查看。"""
        r = lambda h, s: dict(health=h, shield=s, batteries=1, kits=1)
        cases = dict(没盾没人=(r(100, 0), 0, 5, 5), 残血没人=(r(30, 50), 0, 5, 5), 没盾有人=(r(100, 0), 1, 0, 0), 残血有人=(r(30, 0), 1, 0, 0), 满血=(r(100, 50), 0, 5, 5))
        with torch.no_grad():
            return {k: "打药" if (q := self.net(torch.tensor(view(*c, 0.0, remedy(c[0])), dtype=torch.float32)))[1] > q[0] else "不打" for k, c in cases.items()}
