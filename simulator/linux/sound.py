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


class Recorder(threading.Thread):
    def __init__(self, folder, slot):
        super().__init__(daemon=True)
        server = f"unix:{Path(folder) / f'pa{slot}.sock'}"
        self.process = subprocess.Popen(
            ["parec", "-d", "game.monitor", "--format=s16le", f"--rate={RATE}",
             "--channels=2", "--latency-msec=10", "--raw"],
            stdout=subprocess.PIPE, env=dict(os.environ, PULSE_SERVER=server),
        )  # fmt: skip
        self.ring = np.zeros((int(RATE * KEEP), 2), np.float32)
        self.lock = threading.Lock()
        self.total, self.stamp = 0, None
        self.start()

    def run(self):
        while data := self.process.stdout.read(CHUNK * 4):
            block = np.frombuffer(data, "<i2").reshape(-1, 2) / 32768
            with self.lock:
                at = np.arange(self.total, self.total + len(block))
                self.ring[at % len(self.ring)] = block
                self.total += len(block)
                self.stamp = time.monotonic()

    def last(self, count):
        """最近 count 个采样，形状 (count, 2)；录音停止超过 0.5 秒时报错。"""
        with self.lock:
            if self.stamp is None or time.monotonic() - self.stamp > 0.5:
                raise RuntimeError("游戏声音中断")
            at = np.arange(self.total - count, self.total)
            out = self.ring[at % len(self.ring)]
        return out
