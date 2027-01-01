"""真人对手版的实时环境：策略只控制 3 号客户端，对手是另一台机器上的真人。

下标 0 是策略，1 是真人。真人没有画面、声音和键鼠接口，对应位置填空画面，轨迹由训练端丢弃。
服务端经 linux/remote.py 访问。真人离开键鼠时暂停，不再重置出生点。
"""

import os
import threading
import time
from pathlib import Path

import numpy as np
from agentlink import AgentLink
from clients import Client
from duel_env import Hands
from duel_scene import DuelScene, players
from realtime_env import WINDOW, Camera, RealtimeDuel, spectrum
from sound import Recorder

SLOT = 3
ROUND = float(os.environ.get("R5C_ROUND", 20))
IDLE = 3.0  # 度：一回合里真人视角变化小于它、也没走动，就认为离开了

# 准备阶段和回合之间伤害无效；开打时清零计数。
HOLD = 'if ("r5cDuel" in p.s) { table m=expect table(p.s.r5cDuel); m.over=true; };'
GO = (
    "table m=expect table(p.s.r5cDuel); m.over=false; m.lost=-1.0; m.taken=0.0; m.hits=0;"
    "p.SetHealth(p.GetMaxHealth()); p.SetShieldHealth(p.GetShieldHealthMax());"
)


class RivalDuel(RealtimeDuel):
    def __init__(self, folder, token, size, me="RLBot"):
        self.query = AgentLink(Path(folder) / "remote.sock", token)
        people = [n for n in players(self.query) if n != me]
        if len(people) != 1:
            raise RuntimeError(f"需要恰好一名真人对手，当前为 {people}")
        self.leader = people[0]
        self.scene = DuelScene(self.query, (me, self.leader))
        self.clients = [Client(folder, SLOT)]
        self.hands = [Hands(self.clients[0], self.spread)]
        self.cameras = [Camera(self.clients[0], size)]
        self.ears = [Recorder(folder, SLOT)]
        self.blank = np.zeros((size[1], size[0], 3), np.uint8)
        self.quiet = spectrum(np.zeros((WINDOW, 2), np.float32))
        self.owed = [[0.0, 0.0]]
        self.frames, self.round, self.done = [0], 0, True
        self.due, self.beat, self.beats = 0.0, Path(folder) / "training", 0
        self.history, self.watcher, self.error = [], None, None
        self.over = threading.Event()
        self.loot, self.deadline = False, ROUND

    def damage_test(self):
        """只由策略一方开火：真人的枪我们按不了，友军伤害对双方同时生效。"""
        self.release()
        self.scene.reset(0)
        time.sleep(0.6)
        self.scene.face_off()
        time.sleep(0.5)
        self.hands[0].set(("attack",))
        # 真人可能正在走动；开火期间反复放回枪口前，免得打空后误以为没开友军伤害。
        for _ in range(6):
            self.scene.face_off()
            time.sleep(0.12)
        self.release()
        time.sleep(0.3)
        return [self.scene.read()[1]["taken"]]

    def moved(self):
        """真人在上一回合里有没有动过。"""
        rows = [states[1] for _, states in self.history]
        if not rows:
            return True
        yaw = [r["angles"][1] for r in rows]
        spot = np.array([r["pos"][:2] for r in rows])
        return max(yaw) - min(yaw) > IDLE or np.ptp(spot, axis=0).max() > 30

    def wait_for_person(self):
        before = self.scene.read()[1]
        print("真人没有操作，暂停", flush=True)
        while True:
            time.sleep(0.5)
            now = self.scene.read()[1]
            if abs(now["angles"][1] - before["angles"][1]) > IDLE:
                print("继续", flush=True)
                return

    def reset(self, hidden=1.0, facing=(0.0, 25.0), site=None, loot=None):
        if self.round == 0:
            self.ensure_damage()
            self.calibrate()
        else:
            if not self.moved():
                self.wait_for_person()
            if not any(s["taken"] for s in self.history[-1][1]):
                # 靶场设置可能在中途被关掉（开关状态读不到），一回合没有任何伤害就重新检查。
                self.ensure_damage()
        self.release()
        self.owed = [[0.0, 0.0]]
        self.round += 1
        self.scene.reset(self.round % 2, hidden, facing, site)
        self.scene.run(HOLD, HOLD)
        time.sleep(0.6)
        self.scene.highlight(True)
        time.sleep(0.35)
        self.scene.run(GO, GO)
        states = self.scene.read()
        if not all(s["alive"] for s in states) or states[0]["clip"] <= 0:
            raise RuntimeError(f"对战初始状态异常：{states}")
        for s in states:
            s["lit"] = True
        self.hands[0].anchor(states[0]["angles"])
        self.start = states[0]["time"]
        self.history = [(time.monotonic(), states)]
        self.over.clear()
        self.watcher = threading.Thread(target=self.watch, daemon=True)
        self.watcher.start()
        self.due = time.monotonic()

    def observe(self):
        images, stamps, views, aims, sounds, repeated = super().observe()
        other = tuple(self.history[-1][1][1]["angles"][:2])
        return (
            [images[0], self.blank], (stamps[0], stamps[0]), [views[0], other],
            [aims[0], (0.0, 0.0, 0.0)], [sounds[0], self.quiet], repeated,
        )  # fmt: skip


def connect(size):
    return RivalDuel(os.environ["R5C_FRAMES"], os.environ["R5C_TOKEN"], size)
