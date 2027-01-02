"""买东西：看着自己有多少钱，决定买哪把枪、再带什么药；由键盘在真正的购买菜单里按出来。

每把枪、每种药各一个分数，总分是两者相加，按分数随机选（温度逐渐降低）。一次选择只对应一次结果，所以直接回归结果，旧数据可反复用。
不提前屏蔽买不起的枪：菜单会拒绝，空手而归，策略要自己学会看钱。
"""

from collections import deque

import numpy as np
import torch
from torch import nn

# (菜单第几类, 第几把, 武器名, 价格)。顺序与游戏里的菜单相同；第 0 项免费手枪。
GUNS = [
    (1, 1, "mp_weapon_semipistol", 0), (1, 2, "mp_weapon_autopistol", 350), (1, 3, "mp_weapon_wingman", 1000),
    (2, 1, "mp_weapon_shotgun_pistol", 400), (2, 2, "mp_weapon_shotgun", 1500), (2, 3, "mp_weapon_mastiff", 1500), (2, 4, "mp_weapon_energy_shotgun", 1500),
    (3, 1, "mp_weapon_alternator_smg", 1250), (3, 2, "mp_weapon_volt_smg", 1700), (3, 3, "mp_weapon_r97", 1700), (3, 4, "mp_weapon_pdw", 1700),
    (4, 1, "mp_weapon_energy_ar", 2500), (4, 2, "mp_weapon_lstar", 2500), (4, 3, "mp_weapon_hemlok", 3500), (4, 4, "mp_weapon_vinson", 4000), (4, 5, "mp_weapon_rspn101", 4000),
    (5, 1, "mp_weapon_esaw", 4000), (5, 2, "mp_weapon_lmg", 4000),
    (6, 1, "mp_weapon_dmr", 5000), (6, 2, "mp_weapon_defender", 5000),
]  # fmt: skip
NAMES = [g[2] for g in GUNS]
PRICES = np.array([g[3] for g in GUNS])
RICH = 7000
# 枪买完后用剩下的钱带什么：每项是要买的东西 (菜单第几类, 第几个)
BATTERY, KIT = (7, 5), (7, 6)
GEAR = [(), (BATTERY,), (KIT,), (BATTERY, KIT), (BATTERY, BATTERY)]
EACH = 1000


def features(money):
    """钱数，以及它落在哪些价位之上（菜单上看得到价格）。"""
    m = np.asarray(money, np.float32)[:, None]
    steps = np.array(sorted(set(PRICES.tolist())), np.float32)
    return np.concatenate((m / RICH, np.clip((m - steps) / 200 + 0.5, 0, 1)), 1)


def worth(money, gun):
    """第一阶段的成绩：拿到的枪越贵越好；买不起等于白按。0–1。"""
    return PRICES[gun] / max(1, PRICES[PRICES <= money].max()) if PRICES[gun] <= money else 0.0


class Shopper:
    def __init__(self, seed=0):
        size = features([0]).shape[1]
        self.net = nn.Sequential(nn.Linear(size, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, len(GUNS) + len(GEAR)))
        self.optimizer = torch.optim.Adam(self.net.parameters(), 3e-3)
        self.rng = np.random.default_rng(seed)
        self.memory = deque(maxlen=3000)
        self.count = 0

    @property
    def heat(self):
        """选择的随机程度：从 0.5 降到 0.05。"""
        return max(0.05, 0.5 * 0.5 ** (self.count / 300))

    @torch.no_grad()
    def scores(self, money):
        return self.net(torch.from_numpy(features(money)).float()).numpy().astype(np.float64)

    def choose(self, money, greedy=False, heal=False):
        """返回 (枪, 药) 的下标。药只在买完枪还有余钱时选；枪不屏蔽买不起的。"""
        q = self.scores(money)
        guns, gear = q[:, : len(GUNS)], q[:, len(GUNS) :]
        left = np.where(PRICES <= np.asarray(money)[:, None], np.asarray(money)[:, None] - PRICES, np.asarray(money)[:, None])
        cost = np.array([EACH * len(g) for g in GEAR])
        allowed = (cost <= left[..., None]) if heal else np.broadcast_to(cost == 0, (*guns.shape, len(GEAR)))
        both = np.where(allowed, guns[..., None] + gear[:, None], -np.inf).reshape(len(q), -1)
        if not greedy:
            both = both / self.heat + self.rng.gumbel(size=both.shape)
        return np.stack(np.divmod(both.argmax(1), len(GEAR)), 1)

    def learn(self, money, picks, results, steps=30):
        self.memory.extend((m, *p, r) for m, p, r in zip(money, picks, results))
        self.count += len(money)
        m, g, e, r = (np.array(x) for x in zip(*self.memory))
        x, g, e, r = torch.from_numpy(features(m)).float(), torch.from_numpy(g).long(), torch.from_numpy(e).long() + len(GUNS), torch.from_numpy(r).float()
        for _ in range(steps):
            k = torch.randint(len(x), (256,))
            q = self.net(x[k])
            # 不带药的分数定为 0，避免两项之间任意平移
            loss = nn.functional.mse_loss(q.gather(1, g[k, None])[:, 0] + q.gather(1, e[k, None])[:, 0], r[k]) + 0.1 * q[:, len(GUNS)].square().mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return loss.item()

    def restart(self):
        """结果的含义变了（从价格换成真实对枪），旧数据作废，分数保留作起点。"""
        self.memory.clear()
        self.count = 150

    def restore(self, path):
        """旧存档只有枪的分数。"""
        saved, own = torch.load(path, weights_only=True), self.net.state_dict()
        for name, value in saved.items():
            own[name][: len(value)] = value
        if len(saved["4.bias"]) < len(own["4.bias"]):
            own["4.weight"][len(GUNS) :], own["4.bias"][len(GUNS) :] = 0, 0

    def table(self, budgets=(500, 1500, 2000, 3000, 4500, 6500), heal=False):
        kinds = {BATTERY: "电池", KIT: "医疗箱"}
        return {m: "+".join([NAMES[g][10:], *(kinds[x] for x in GEAR[e])]) for m, (g, e) in zip(budgets, self.choose(budgets, greedy=True, heal=heal))}
