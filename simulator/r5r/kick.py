"""后坐力把镜头抬高多少：客户端脚本逐帧写进日志（arena.py 的 RL_View），这里按画面时刻查。只用来算训练标签。"""

import bisect
import os
import re
import time
from datetime import datetime
from pathlib import Path

LINE = re.compile(rb"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\].*?RV(\d)\|(-?[\d.e-]+)\|(-?[\d.e-]+)")
LAG = 0.04  # 脚本写日志到这一帧画面显示（秒），四种枪实测 30–50 ms
KEEP = 20000  # 每人最多保留多少条


class Kick:
    def __init__(self, folder, count):
        self.folder = Path(folder)
        # 只读从现在起新写的；旧会话里有同一编号的记录，混进来时间就乱了
        self.files = {}
        for path in self.folder.glob("*/script.log"):
            self.files[path] = f = path.open("rb")
            f.seek(0, os.SEEK_END)
        self.rest = {}  # 每个文件末尾还没写完的半行
        self.times = [[] for _ in range(count)]
        self.moves = [[] for _ in range(count)]

    def fresh(self, path):
        """这份日志新写完的行。日志满 10 MB 会改名（script.1.log …）并新开一份，所以先读完手里的旧文件，再换到新的。"""
        data = self.rest.pop(path, b"")
        if path not in self.files:
            self.files[path] = path.open("rb")
        data += self.files[path].read()
        try:
            now = path.stat().st_ino
        except FileNotFoundError:  # 正好在改名
            now = None
        if now is not None and now != os.fstat(self.files[path].fileno()).st_ino:
            data += self.files[path].read()
            self.files[path].close()
            self.files[path] = path.open("rb")
            data += b"\n" * (not data.endswith(b"\n")) + self.files[path].read()
        end = data.rfind(b"\n") + 1
        self.rest[path] = data[end:]
        return data[:end].splitlines()

    def poll(self):
        """读新增的日志行。日志用墙钟，画面用单调时钟，同一台机器上只差一个常数。"""
        shift = time.time() - time.monotonic()
        for path in self.folder.glob("*/script.log"):
            for line in self.fresh(path):
                if m := LINE.match(line):
                    i = int(m[2]) - 1
                    if i < len(self.times):
                        self.times[i].append(datetime.fromisoformat(m[1].decode()).timestamp() - shift + LAG)
                        self.moves[i].append((float(m[3]), float(m[4])))
        for i in range(len(self.times)):
            del self.times[i][:-KEEP], self.moves[i][:-KEEP]

    def wait(self, until, timeout=1.5):
        """等所有人的日志都写到 until；返回是否等到。"""
        limit = time.monotonic() + timeout
        while True:
            self.poll()
            if all(t and t[-1] >= until for t in self.times):
                return True
            if time.monotonic() > limit:
                return False
            time.sleep(0.02)

    def __call__(self, i, t):
        """(俯仰, 水平) 偏移，度；俯仰为负是抬高。"""
        times, moves = self.times[i], self.moves[i]
        k = bisect.bisect_right(times, t)
        if not 0 < k < len(times):
            return (0.0, 0.0)
        a, b = times[k - 1], times[k]
        w = (t - a) / (b - a) if b > a else 0.0
        return tuple(u + w * (v - u) for u, v in zip(moves[k - 1], moves[k]))
