"""Linux 双人对战环境：两个客户端在同一沙箱内，画面走共享内存，键鼠走 Unix socket。

决策与服务端 20 Hz 时钟锁步（查询恰好在下一个时钟返回）；键鼠由独立线程按 60 Hz 发送，
把一步内的转动分到相邻的画面帧里。接口与 rl/duel_train.py 的 DuelLink 相同，
区别是 images 直接为 216×384×3 的 RGB 数组。
"""

import bisect
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "rl")]
from agentlink import AgentLink  # noqa: E402
from clients import Client  # noqa: E402
from duel_scene import DuelScene, players  # noqa: E402
from duel_task import ACTIONS, DEADLINE, finished  # noqa: E402

KEYS = dict(
    forward="W", back="S", left="A", right="D", sprint="LSHIFT",
    jump="SPACE", crouch="LCTRL", attack="MOUSE1", reload="R",
    aim="MOUSE2", interact="F", battery="8", kit="6", holster="1",
)  # fmt: skip
TICK = 0.05
HORIZON = round(DEADLINE / TICK) + 20
RATE = 60
SPREAD = 2  # 一步的转动分几次发送，须在下一个时钟前发完
# 动作表按每计数 0.0374° 定义；本机实测 0.0748°，减半后角度一致。
COUNTS = 0.5 * float(os.environ.get("R5C_TURN", 1))
COUNT_DEGREES = 0.0748
# 开镜（一倍镜）约 0.25 秒到位；到位后每计数 0.0553°。
ZOOM_TIME, ZOOM_TURN = 0.25, 0.0553 / 0.0748
ZOOM_FOCAL = float(os.environ.get("R5C_ZOOM_FOCAL", 142.97 / 83.27))  # 一倍镜把画面放大多少，与 rl/vision.py 相同


def turn_scale(zoom):
    """开镜后每计数转角是腰射的多少。zoom 为 1 是一倍镜；高倍镜大于 1，此时转角与放大倍数成反比（实测两档都符合）。"""
    if zoom <= 1:
        return 1 + (ZOOM_TURN - 1) * zoom
    return ZOOM_TURN * ZOOM_FOCAL / (1 + (ZOOM_FOCAL - 1) * zoom)


LIT = 0.35  # 开局后多久清除高亮；加上约 0.17 秒的消失时间，共约 0.5 秒
CHECK_EVERY = 40
MAX_LATENCY = float(os.environ.get("R5C_MAX_LATENCY", 0.05))  # 实测多为 8–26 ms，更大多半是误测；显卡占满时真会到 60 ms


class Hands(threading.Thread):
    """一个客户端的键鼠线程：持续发送当前按键，并逐帧送出剩余转动。"""

    power, rise, steady = 1.0, ZOOM_TIME, False  # 镜的倍率（以一倍镜为 1）、到位用时、开镜时禁止冲刺

    def __init__(self, client, spread=SPREAD):
        super().__init__(daemon=True)
        self.client, self.spread = client, spread
        self.lock = threading.Lock()
        self.keys, self.moves, self.error = [], [], None
        self.sent = 0
        # 已发出的转动：时刻（秒）和此后的累计视角（俯仰、水平）。
        self.times, self.angles = [0.0], [(0.0, 0.0)]
        self.latency = 0.02  # 发送鼠标 → 画面
        self.delay = 0.05  # 发送鼠标 → 服务端记录
        self.offset = [0.0, 0.0]  # 后坐力等造成的偏差，由服务端读数校正
        self.aims = [(0.0, False)]  # 开镜键变化的时刻
        self.wake = threading.Event()
        self.start()

    def set(self, keys=(), dx=0, dy=0):
        if self.error:
            raise RuntimeError(f"输入中断：{self.error}")
        if self.steady and "aim" in keys:
            keys = [k for k in keys if k != "sprint"]
        dx, dy = round(dx * COUNTS), round(dy * COUNTS)
        parts = []
        for left in range(self.spread, 0, -1):
            x, y = round(dx / left), round(dy / left)
            parts.append((x, y))
            dx, dy = dx - x, dy - y
        with self.lock:
            self.keys = [KEYS[k] for k in keys if k in KEYS]
            # 未发完的转动并入本步，不丢失。
            rest = [sum(v) for v in zip(*self.moves)] or [0, 0]
            parts[0] = (parts[0][0] + rest[0], parts[0][1] + rest[1])
            self.moves = parts
        self.wake.set()

    def anchor(self, angles):
        """静止时把推算视角对齐到服务端记录。"""
        with self.lock:
            self.times, self.angles = [0.0], [tuple(angles[:2])]
            self.offset = [0.0, 0.0]
            self.aims = [(0.0, self.aims[-1][1])]

    def zoom(self, stamp):
        """某一帧画面里的开镜程度，只由自己发出的按键推算；一倍镜到位为 1，高倍镜到位为 power。"""
        t, z = stamp - self.latency, 0.0
        aims = self.aims
        for k, (at, down) in enumerate(aims):
            if at >= t:
                break
            until = min(t, aims[k + 1][0]) if k + 1 < len(aims) else t
            change = (until - at) / self.rise
            z = min(1.0, z + change) if down else max(0.0, z - change)
        return z * self.power

    def turned(self, dx, dy):
        pitch, yaw = self.angles[-1]
        scale = turn_scale(self.zoom(time.monotonic() + self.latency))
        dx, dy = dx * scale, dy * scale
        drift = self.offset[0]
        pitch = max(-89 - drift, min(89 - drift, pitch + dy * COUNT_DEGREES))
        self.angles.append((pitch, yaw - dx * COUNT_DEGREES))
        self.times.append(time.monotonic())

    def view(self, stamp):
        """某一帧画面对应的视角；stamp 为画面时刻（单调时钟，秒）。"""
        with self.lock:
            turned = self.before(stamp - self.latency)
            return tuple(a + b for a, b in zip(turned, self.offset))

    def pending(self, stamp):
        """已发出、但这一帧画面还没反映的转动（度）：向右、向下为正。"""
        with self.lock:
            pitch, yaw = self.before(stamp - self.latency)
            last_pitch, last_yaw = self.angles[-1]
            dx, dy = [sum(v) for v in zip(*self.moves)] or [0, 0]
        k = COUNT_DEGREES * turn_scale(self.zoom(stamp))
        return yaw - last_yaw + dx * k, last_pitch - pitch + dy * k

    def before(self, moment):
        at = bisect.bisect_right(self.times, moment) - 1
        return self.angles[max(0, at)]

    def correct(self, moment, angles, gain=0.2):
        """用服务端在 moment 返回的视角缓慢修正偏差；转动中的误差会平均掉。"""
        with self.lock:
            turned = self.before(moment - self.delay)
            for k in (0, 1):
                error = angles[k] - turned[k] - self.offset[k]
                if k:
                    error = (error + 180) % 360 - 180
                self.offset[k] += gain * error

    def run(self):
        try:
            while True:
                self.wake.wait(1 / RATE)
                self.wake.clear()
                with self.lock:
                    keys = self.keys
                    dx, dy = self.moves.pop(0) if self.moves else (0, 0)
                answer = self.client.act(keys, dx, dy)
                if not answer.get("ok"):
                    raise RuntimeError(answer.get("error"))
                self.sent += 1
                with self.lock:
                    down = KEYS["aim"] in keys
                    if down != self.aims[-1][1]:
                        self.aims = [*self.aims, (time.monotonic(), down)]
                    if dx or dy:
                        self.turned(dx, dy)
        except Exception as exc:
            self.error = repr(exc)


class LocalDuel:
    spread = SPREAD

    def __init__(self, folder, token):
        query = AgentLink(Path(folder) / "server.sock", token)
        names = players(query)
        if len(names) != 2:
            raise RuntimeError(f"需要恰好两名玩家，当前为 {names}")
        # 先进入的玩家是一号客户端，也是队长。
        names.sort(key=lambda n: n.startswith("Player"))
        self.leader = names[0]
        self.scene = DuelScene(query, names)
        self.clients = [Client(folder, n) for n in (1, 2)]
        self.hands = [Hands(c, self.spread) for c in self.clients]
        self.round, self.done = 0, True
        self.frames = [0, 0]

    def release(self):
        for hand in self.hands:
            hand.set()
        time.sleep(0.1)

    def calibrate(self, tries=3):
        """测两个客户端的鼠标延迟。结果可疑就重测，仍不行则沿用上次的好值。"""
        good = self.calibrated = getattr(self, "calibrated", {})
        for _ in range(tries):
            sure = True
            for i, (hand, score) in enumerate(zip(self.hands, self.measure_latency())):
                if score >= 0.5 and hand.latency <= MAX_LATENCY:
                    good[i] = hand.latency, hand.delay
                else:
                    sure = False
            if sure:
                return
        if len(good) < len(self.hands):
            raise RuntimeError("无法标定鼠标延迟")
        for i, hand in enumerate(self.hands):
            hand.latency, hand.delay = good[i]
        print("标定结果可疑，沿用上次的好值", flush=True)

    def measure_latency(self, seconds=4.0):
        """随机左右转动，用画面位移测出每个客户端从发送鼠标到出图的延迟。"""
        import cv2
        import numpy as np

        self.scene.face_off()
        time.sleep(0.6)
        for hand in self.hands:
            hand.anchor((0.0, 0.0))
        frames = [[] for _ in self.clients]
        stop = time.monotonic() + seconds

        def grab(i):
            n = self.clients[i].frames.latest
            while time.monotonic() < stop:
                n, stamp, image = self.clients[i].frames.read(n, size=(320, 180))
                gray = cv2.cvtColor(image[30:100], cv2.COLOR_RGB2GRAY)
                frames[i].append((stamp / 1e9, gray.astype(np.float32)))

        threads = [threading.Thread(target=grab, args=(i,)) for i in range(len(self.clients))]
        for t in threads:
            t.start()
        rng, side, reads = random.Random(1), 1, []
        while time.monotonic() < stop - 0.1:
            side = -side
            for hand in self.hands:
                hand.set((), dx=side * rng.choice((30, 45, 60)) / COUNTS)
            states = self.scene.read()
            reads.append(
                (time.monotonic(), [s["angles"][1] for s in states])
            )
            time.sleep(rng.uniform(0, 0.04))
        for t in threads:
            t.join()
        window, quality = cv2.createHanningWindow((320, 70), cv2.CV_32F), []
        for i, (hand, shots) in enumerate(zip(self.hands, frames)):
            shift = [
                cv2.phaseCorrelate(a[1], b[1], window)[0][0]
                for a, b in zip(shots, shots[1:])
            ]
            scores = []
            for ms in range(0, 80, 2):
                hand.latency = ms / 1000
                yaw = [hand.view(t)[1] for t, _ in shots]
                scores.append((np.corrcoef(np.diff(yaw), shift)[0, 1], ms))
            score, ms = max(scores)
            hand.latency = ms / 1000
            fits = []
            for wait in range(0, 160, 2):
                errors = [
                    (yaw[i] - hand.before(t - wait / 1000)[1] + 360) % 360
                    for t, yaw in reads[3:]
                ]
                turn = np.exp(1j * np.deg2rad(errors))
                fits.append((float(abs(turn.mean())), wait))
            fit, wait = max(fits)
            hand.delay = wait / 1000
            spread = math.degrees(math.sqrt(max(0.0, 2 * (1 - fit))))
            print(
                f"鼠标到画面 {ms} ms（相关 {score:.2f}），"
                f"到服务端 {wait} ms（误差 {spread:.1f}°）",
                flush=True,
            )
            quality.append(score)
        self.release()
        return quality

    def damage_test(self):
        self.release()
        self.scene.reset(0)
        time.sleep(0.6)
        self.scene.face_off()
        time.sleep(0.6)
        for hand in self.hands:
            hand.set(("attack",))
        time.sleep(0.6)
        self.release()
        time.sleep(0.2)
        return [s["taken"] for s in self.scene.read()]

    def ensure_damage(self):
        for _ in range(5):
            taken = self.damage_test()
            print(f"友军伤害检查：双方受到 {taken}", flush=True)
            if all(taken):
                return
            if not any(taken):
                self.scene.toggle_friendly_fire(self.leader)
                time.sleep(0.8)
        raise RuntimeError("双方无法互相造成伤害，停止训练")

    def observe(self, mark):
        images, ages, views = [], [], []
        for i, client in enumerate(self.clients):
            while True:
                n, stamp, image = client.frames.read(
                    self.frames[i], size=(384, 216)
                )
                self.frames[i] = n
                if stamp > mark:
                    break
            images.append(image)
            views.append(self.hands[i].view(stamp / 1e9))
            ages.append((time.monotonic_ns() - stamp) / 1e6)
        return images, ages, views

    def reset(self):
        if self.round % CHECK_EVERY == 0:
            self.ensure_damage()
            self.calibrate()
        self.release()
        self.round += 1
        self.scene.reset(self.round % 2)
        time.sleep(0.7)
        self.scene.highlight(True)
        time.sleep(0.35)  # 轮廓完全显示后再开始计时
        states = self.scene.read()
        for s in states:
            if not s["alive"] or s["hits"] or s["clip"] <= 0:
                raise RuntimeError(f"对战初始状态异常：{s}")
            s["lit"] = True
        self.start = states[0]["time"]
        self.step_index, self.done, self.lit = 0, False, True
        self.clock = time.perf_counter()
        for hand, s in zip(self.hands, states):
            hand.anchor(s["angles"])
        images, _, views = self.observe(time.monotonic_ns())
        for s, view in zip(states, views):
            s["view"] = view
        return dict(states=states, done=False), images

    def step(self, actions):
        if self.done:
            raise RuntimeError("调用 step 前需要 reset")
        for hand, action in zip(self.hands, actions):
            move, dx, dy, key = (h[i] for h, i in zip(ACTIONS, action))
            hand.set((*move, key), dx, dy)
        states = self.scene.read()
        mark = time.monotonic_ns()
        if self.lit and states[0]["time"] - self.start >= LIT:
            self.scene.highlight(False)
            self.lit = False
        for s in states:
            s["lit"] = states[0]["time"] - self.start < 0.5
        self.step_index += 1
        self.done = finished(self.start, states, self.step_index, HORIZON)
        if self.done:
            self.release()
        for hand, s in zip(self.hands, states):
            hand.correct(mark / 1e9, s["angles"])
        images, ages, views = self.observe(mark)
        for s, view in zip(states, views):
            s["view"] = view
        now = time.perf_counter()
        row = dict(
            states=states, done=self.done, frame_ms=round(max(ages), 1),
            step_ms=round((now - self.clock) * 1000, 1),
        )  # fmt: skip
        self.clock = now
        return row, images


def connect():
    return LocalDuel(os.environ["R5C_FRAMES"], os.environ["R5C_TOKEN"])
