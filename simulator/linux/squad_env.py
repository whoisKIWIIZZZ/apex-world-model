"""多人小队对战环境：在 RealtimeDuel 上扩展到每队 1–3 人。"""

import math
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
from agentlink import AgentLink
from clients import Client
from duel_env import CHECK_EVERY, COUNT_DEGREES, COUNTS, Hands
from duel_scene import players
from realtime_env import HZ, WINDOW, Camera, RealtimeDuel, spectrum
from sound import RATE, Recorder
from squad_task import finished
from squads import Squads, aim

HEAR = 60 // HZ  # 每步补几段声音，使时间分辨率与 60 Hz 时相同
IDLE = [0, 0, 0, 3, 0, 0]  # 什么都不按


class SquadDuel(RealtimeDuel):
    def recoil(self, until):
        """能不能查到 until 之前的后坐力；能时用 self.kick(第几人, 时刻)。"""
        return False

    def __init__(self, folder, token, size, each):
        """each：每队人数。客户端按编号排序，前一半是甲队，每队多出来的人到场外等。"""
        query = AgentLink(Path(folder) / "server.sock", token)
        found = players(query)
        slot = {n: int(n[6:]) if n.startswith("Player") and n[6:].isdigit() else 1 for n in found}
        names = sorted(found, key=slot.get)
        half = len(names) // 2
        if half < each:
            raise RuntimeError(f"{each}v{each} 需要 {2 * each} 人，现在是 {len(names)} 人")
        used = names[:each] + names[half : half + each]
        self.scene = Squads(query, used)
        print("分队", self.scene.setup(), flush=True)
        if rest := [n for n in names if n not in used]:
            self.scene.sideline(rest)
        self.clients = [Client(folder, slot[n]) for n in used]
        self.hands = [Hands(c, max(1, 60 // HZ)) for c in self.clients]
        self.cameras = [Camera(c, size) for c in self.clients]
        self.ears = [Recorder(folder, slot[n]) for n in used]
        self.size, self.count, self.round = size, 2 * each, 0
        self.frames = [0] * self.count
        self.owed = [[0.0, 0.0] for _ in used]
        self.due, self.beat, self.beats = 0.0, Path(folder) / "training", 0
        self.history, self.watcher, self.error = [], None, None
        self.over = threading.Event()
        self.rng, self.strafe = random.Random(5), {}

    def watch(self):
        benched = set()
        try:
            while not self.over.is_set():
                rows = self.scene.read()
                mark = time.monotonic()
                for hand, r in zip(self.hands, rows):
                    if not r["out"]:
                        hand.correct(mark, r["angles"])
                self.history.append((mark, rows))
                if finished(self.start, rows):
                    self.over.set()
                elif new := {i for i, r in enumerate(rows) if r["out"]} - benched:
                    self.scene.bench(new)
                    benched |= new
        except Exception as exc:
            self.error = exc
            self.over.set()

    def reset(self, gap, turn):
        if self.round % CHECK_EVERY == 0:
            self.calibrate()
        self.release()
        self.owed = [[0.0, 0.0] for _ in self.hands]
        self.round += 1
        self.scene.reset(self.round % 2, gap, turn)
        time.sleep(0.9)
        rows = self.scene.read()
        for hand, r in zip(self.hands, rows):
            if r["out"] or r["left"] < 200 or r["clip"] <= 0:
                raise RuntimeError(f"对战初始状态异常：{r}")
            hand.anchor(r["angles"])
        self.start = rows[0]["time"]
        self.history = [(time.monotonic(), rows)]
        self.over.clear()
        self.watcher = threading.Thread(target=self.watch, daemon=True)
        self.watcher.start()
        self.due = time.monotonic()

    def listen(self):
        """每人最近一步内的 HEAR 段频谱，形状 (人数, HEAR, 频段)。"""
        hop = RATE // 60
        out = []
        for ear in self.ears:
            x = ear.last(WINDOW + hop * (HEAR - 1))
            out.append([spectrum(x[hop * k : hop * k + WINDOW]) for k in range(HEAR)])
        return np.array(out, np.float32)

    def script(self, who):
        """脚本陪练：用服务端坐标打最近的可见对手。须在 act 之后调用，覆盖这些人的键鼠。"""
        rows = self.history[-1][1]
        now = time.monotonic()
        for i in who:
            me = rows[i]
            enemy = [r for r in rows if r["team"] != me["team"] and not r["out"] and r.get("lane") == me.get("lane")]
            if me["out"] or not enemy:
                self.hands[i].set()
                continue
            seen = [rows[j] for j in me["see"]]
            right, down, far = min((aim(me, f) for f in seen or enemy), key=lambda a: a[2])
            if not seen and me.get("way"):  # 有路线就沿路线冲过去
                x, y = (me["way"][k] - me["pos"][k] for k in (0, 1))
                right = (me["angles"][1] - math.degrees(math.atan2(y, x)) + 180) % 360 - 180
                step = [max(-12.0, min(12.0, 0.25 * v)) / (COUNT_DEGREES * COUNTS) for v in (right, -me["angles"][0])]
                self.hands[i].set(["forward", "sprint"] if abs(right) < 45 else ["forward"] if abs(right) < 90 else [], *step)
                continue
            way, until = self.strafe.get(i, ("left", 0.0))
            if now > until:
                way, until = self.rng.choice(("left", "right")), now + self.rng.uniform(0.4, 1.0)
                self.strafe[i] = way, until
            keys = [way]
            if not seen or far > 300:
                keys.append("forward")
            if me["clip"] == 0:
                keys.append("reload")
            elif seen and math.hypot(right, down) < 4:
                keys.append("attack")
            step = [max(-12.0, min(12.0, 0.25 * v)) / (COUNT_DEGREES * COUNTS) for v in (right, down)]
            self.hands[i].set(keys, *step)


def connect(size, each):
    return SquadDuel(os.environ["R5C_FRAMES"], os.environ["R5C_TOKEN"], size, each)
