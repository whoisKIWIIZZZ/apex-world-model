"""录取一个客户端的游戏声音。每个客户端有独立的 PulseAudio 空设备，socket 为 <帧目录>/pa<n>.sock。"""

import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

RATE = 24000
CHUNK = 240  # 10 ms
KEEP = 2.0
QUIET, RETRY, LOST = 0.5, 2.0, 10.0  # 断多少秒：当作静音、重启录音、报错


class Recorder(threading.Thread):
    def __init__(self, folder, slot):
        super().__init__(daemon=True)
        self.server = f"unix:{Path(folder) / f'pa{slot}.sock'}"
        self.ring = np.zeros((int(RATE * KEEP), 2), np.float32)
        self.lock = threading.Lock()
        self.total, self.stamp, self.process = 0, time.monotonic(), None
        self.began = self.stamp
        self.start()
        threading.Thread(target=self.guard, daemon=True).start()

    def run(self):
        while True:
            self.process = subprocess.Popen(
                ["parec", "-d", "game.monitor", "--format=s16le", f"--rate={RATE}",
                 "--channels=2", "--latency-msec=10", "--raw"],
                stdout=subprocess.PIPE, env=dict(os.environ, PULSE_SERVER=self.server),
            )  # fmt: skip
            self.began = time.monotonic()
            while data := self.process.stdout.read(CHUNK * 4):
                self.keep(data)
            self.process.wait()
            time.sleep(0.5)

    def keep(self, data):
        block = np.frombuffer(data[: len(data) // 4 * 4], "<i2").reshape(-1, 2) / 32768
        with self.lock:
            at = np.arange(self.total, self.total + len(block))
            self.ring[at % len(self.ring)] = block
            self.total += len(block)
            self.stamp = time.monotonic()

    def guard(self):
        """录音卡住时结束它，由 run 重新启动。"""
        while True:
            time.sleep(0.5)
            now = time.monotonic()
            if self.process and self.process.poll() is None and now - max(self.stamp, self.began) > RETRY:
                print("录音卡住，重新启动", flush=True)
                self.process.kill()

    def last(self, count):
        """最近 count 个采样，形状 (count, 2)；短暂中断时为静音，持续 LOST 秒才报错。"""
        with self.lock:
            gap = time.monotonic() - self.stamp
            if gap > LOST:
                raise RuntimeError("游戏声音中断")
            if gap > QUIET:
                return np.zeros((count, 2), np.float32)
            at = np.arange(self.total - count, self.total)
            return self.ring[at % len(self.ring)]
