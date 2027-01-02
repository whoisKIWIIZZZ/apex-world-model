"""60 Hz 实时对战环境：按固定时钟取双方最新画面决策，不等服务端。

服务端每秒只更新 20 次，由后台线程连续读取；伤害和胜负在读到时计入当时那一步。
一名玩家的画面、动作和定位标签都按画面时刻对齐，标签在回合结束后插值得到。
"""

import os
import threading
import time
from pathlib import Path

import numpy as np
from duel_env import (
    ACTIONS, CHECK_EVERY, COUNT_DEGREES, COUNTS, LIT, LocalDuel, turn_scale,
)  # fmt: skip
from duel_task import DEADLINE, LOOT_DEADLINE, finished
from sound import RATE, Recorder

# 自己的位置由客户端预测，比服务端记录早约一个时钟。
AHEAD = 0.05
HZ = int(os.environ.get("R5C_HZ", 60))  # 每秒决策次数；按帧数写的时长都随它换算
PERIOD = 1 / HZ
# 大转身的可选角度（度，右为正），0 表示精细瞄准。
# 前 SEEK_MOVE 帧转完，余下几帧停住，等画面稳定后再决定下一次。
SPIN = float(os.environ.get("R5C_SPIN", 1))  # 大转身的速度倍数；1 为 0.4 秒转 90°、停 0.1 秒
SEEK, SEEK_MOVE, SEEK_HOLD = (0, -15, 15, -40, 40, -90, 90), round(24 * HZ / 60 / SPIN), round(24 * HZ / 60 / SPIN) + max(2, round(6 * HZ / 60 / SPIN))
MOVE_HOLD = 18 * HZ // 60  # 移动每 0.3 秒重选一次
PRESS = 12 * HZ // 60  # 60 Hz 时 拾取、换弹键每 12 帧点按一次
WINDOW = 800  # 每步取最近 33 ms 的声音
BANDS = 24
# 准星平滑：每次选的转动不在一帧内发完，而是按指数衰减摊到之后几帧，总角度不变。
# 每帧发出剩余量的 SMOOTH（0.3 约合 40 ms 的平均延迟）；1 为不平滑。
SMOOTH = float(os.environ.get("R5C_SMOOTH", 0.3))
EDGES = np.geomspace(60, RATE / 2, BANDS + 1)
_bins = np.fft.rfftfreq(WINDOW, 1 / RATE)
# 低频段比一个频点还窄时取最近的频点。
FILTERS = np.stack([
    ((_bins >= a) & (_bins < b)) | (np.arange(len(_bins)) == np.argmin(abs(_bins - (a * b) ** 0.5)))
    for a, b in zip(EDGES, EDGES[1:])
]).astype(np.float32)  # fmt: skip


def spectrum(samples):
    """双声道 → 24 个频段的响度（左右平均）和左右差，约在 ±1 内。"""
    power = np.abs(np.fft.rfft(samples * np.hanning(WINDOW)[:, None], axis=0)) ** 2
    level = np.log10(FILTERS @ power + 1e-5)
    return np.concatenate((level.mean(1) / 3, (level[:, 0] - level[:, 1]) / 2)).astype(np.float32)


class Camera(threading.Thread):
    """持续取一名玩家的最新画面并缩放，主循环取用时不必等待。"""

    def __init__(self, client, size):
        super().__init__(daemon=True)
        self.client, self.size = client, size
        self.last = self.error = None
        import cv2

        cv2.setNumThreads(1)  # 每路本来就有一个线程；默认的线程池会互相抢，六路时把编码从 23 ms 拖到 46 ms
        self.start()

    def run(self):
        n = 0
        while True:
            try:
                n, stamp, image = self.client.frames.read(n, size=self.size)
                self.last, self.error = (n, stamp / 1e9, image), None
            except Exception as exc:
                self.error, n = exc, 0
                time.sleep(0.2)


class RealtimeDuel(LocalDuel):
    spread = 1  # 每帧都有新动作，转动不再拆分

    def __init__(self, folder, token, size):
        super().__init__(folder, token)
        self.size = size
        self.cameras = [Camera(c, size) for c in self.clients]
        self.ears = [Recorder(folder, n) for n in (1, 2)]
        self.owed = [[0.0, 0.0], [0.0, 0.0]]  # 已选定、尚未发出的转动（右、下）
        self.due = 0.0
        self.beat = Path(folder) / "training"  # 网页据此判断是否在训练
        self.beats = 0
        self.history, self.watcher, self.error = [], None, None
        self.over = threading.Event()

    def watch(self):
        """回合内唯一访问服务端的线程。"""
        lit = True
        try:
            while not self.over.is_set():
                states = self.scene.read()
                mark = time.monotonic()
                for hand, s in zip(self.hands, states):
                    hand.correct(mark, s["angles"])
                for s in states:
                    s["lit"] = states[0]["time"] - self.start < 0.5
                self.history.append((mark, states))
                if finished(self.start, states, 0, deadline=self.deadline):
                    self.over.set()
                elif lit and states[0]["time"] - self.start >= LIT:
                    self.scene.highlight(False)
                    lit = False
        except Exception as exc:
            self.error = exc
            self.over.set()

    def observe(self):
        """等到下一个 1/60 秒；返回双方最新画面、画面时刻、该帧视角、（开镜程度，未显示的转动）、刚听到的声音、是否为重复帧。"""
        if self.beats % 60 == 0:
            self.beat.touch()
        self.beats += 1
        now = time.monotonic()
        # 落后时从现在重新计时，不连续补步。
        self.due = max(self.due + PERIOD, now)
        time.sleep(self.due - now)
        shots = [c.last for c in self.cameras]
        for c, shot in zip(self.cameras, shots):
            if c.error or shot is None or self.due - shot[1] > 1:
                raise RuntimeError(f"客户端画面中断：{c.error}")
        numbers, stamps, images = zip(*shots)
        repeated = [n == old for n, old in zip(numbers, self.frames)]
        self.frames = list(numbers)
        views = [h.view(t) for h, t in zip(self.hands, stamps)]
        aims = []
        for h, t, owed in zip(self.hands, stamps, self.owed):
            # 平滑后还没发出的部分也算“画面尚未反映的转动”，否则会重复修正、来回过冲。
            zoom = h.zoom(t)
            k = COUNTS * COUNT_DEGREES * turn_scale(zoom)
            right, down = h.pending(t)
            aims.append((zoom, right + owed[0] * k, down + owed[1] * k))
        sounds = [spectrum(r.last(WINDOW)) for r in self.ears]
        return images, stamps, views, aims, sounds, repeated

    def reset(self, hidden=1.0, facing=(0.0, 25.0), site=None, loot=None):
        """loot 为捡枪任务的难度（0–1）；None 时出生就有枪。"""
        if self.round % CHECK_EVERY == 0:
            self.ensure_damage()
            self.calibrate()
        self.release()
        self.owed = [[0.0, 0.0], [0.0, 0.0]]
        self.round += 1
        self.loot, self.deadline = loot is not None, DEADLINE if loot is None else LOOT_DEADLINE
        if self.loot:
            self.scene.reset_loot(self.round % 2, loot)
        else:
            self.scene.reset(self.round % 2, hidden, facing, site)
        time.sleep(0.7)
        self.scene.highlight(True)
        time.sleep(0.35)
        states = self.scene.read()
        for hand, s in zip(self.hands, states):
            if not s["alive"] or s["hits"] or (s["clip"] <= 0) != self.loot:
                raise RuntimeError(f"对战初始状态异常：{s}")
            s["lit"] = True
            hand.anchor(s["angles"])
        self.start = states[0]["time"]
        self.history = [(time.monotonic(), states)]
        self.over.clear()
        self.watcher = threading.Thread(target=self.watch, daemon=True)
        self.watcher.start()
        self.due = time.monotonic()

    taps = ()  # 每人另外要按的键，如打药

    def act(self, actions, k, armed=(True, True)):
        """k 为回合内的步数，决定大转身进行到哪里；armed 为策略自己判断的“能不能打”。"""
        for i, (hand, action, ready, owed) in enumerate(zip(self.hands, actions, armed, self.owed)):
            move, dx, dy, key = (h[i] for h, i in zip(ACTIONS, action))
            phase = k % MOVE_HOLD / MOVE_HOLD
            if phase >= 0.5:
                move = [m for m in move if m != "jump"]  # 按下的瞬间才起跳，所以中途松开
            elif phase < 0.34 and "sprint" in move:
                move = [m for m in move if m != "crouch"]  # 滑铲要先跑起来
            aim = ("aim",) if action[4] and ready else ()
            if ready and key == "interact" or not ready and key == "attack":
                key = None  # 有枪不捡，没枪不挥拳
            elif key in ("interact", "reload") and k % PRESS >= PRESS // 2:
                key = None  # 按下的瞬间才生效（掏枪时按的换弹会被忽略），所以反复点按
            if seek := SEEK[action[5]]:
                # 大转身：把整个角度平均分到 SEEK_MOVE 帧，期间不用精细转动。
                scale = turn_scale(hand.zoom(time.monotonic()))
                dx = (k % SEEK_HOLD < SEEK_MOVE) * seek / SEEK_MOVE / (COUNT_DEGREES * scale * COUNTS)
                owed[0] = 0.0
            else:
                dx = self.ease(owed, 0, dx)
            hand.set((*move, *aim, key, *(self.taps[i] if self.taps else ())), dx, self.ease(owed, 1, dy))

    @staticmethod
    def ease(owed, axis, wanted):
        """加入新选的转动，返回这一帧发出的量（鼠标计数取整，余数留到下一帧）。"""
        owed[axis] += wanted
        left = owed[axis] * COUNTS
        count = round(left * SMOOTH)
        if not count and abs(left) >= 1:
            count = 1 if left > 0 else -1  # 微调：剩下的够一个计数就发出去
        sent = count / COUNTS
        owed[axis] -= sent
        return sent

    def finish(self):
        self.over.set()
        self.watcher.join()
        self.release()
        if self.error:
            raise self.error


def moment(history, t, i):
    """时刻 t 玩家 i 的状态；位置在相邻两次服务端读数之间线性插值。"""
    k = 1
    while k < len(history) - 1 and history[k][0] < t:
        k += 1
    (t0, a), (t1, b) = history[k - 1], history[min(k, len(history) - 1)]
    w = min(1.0, max(0.0, (t - t0) / (t1 - t0))) if t1 > t0 else 0.0
    old, new = a[i], b[i]
    near = dict(new if w > 0.5 else old)
    for key in ("target", "eye"):
        near[key] = [p + w * (q - p) for p, q in zip(old[key], new[key])]
    return near


def frame_state(history, t, i, view):
    """一帧画面对应的状态：对手位置取画面时刻，自己的眼睛取稍后的预测位置。"""
    s = moment(history, t, i)
    s["eye"] = moment(history, t + AHEAD, i)["eye"]
    s["view"] = view
    return s


def connect(size):
    return RealtimeDuel(
        os.environ["R5C_FRAMES"], os.environ["R5C_TOKEN"], size
    )
