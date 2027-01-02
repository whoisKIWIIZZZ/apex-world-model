"""后坐力把镜头抬高多少：客户端脚本逐帧写进日志（arena.py 的 RL_View），这里按画面时刻查。只用来算训练标签。"""

import bisect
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
        self.at = {p: p.stat().st_size for p in self.folder.glob("*/script.log")}
        self.times = [[] for _ in range(count)]
        self.moves = [[] for _ in range(count)]

    def poll(self):
        """读新增的日志行。日志用墙钟，画面用单调时钟，同一台机器上只差一个常数。"""
        shift = time.time() - time.monotonic()
        for path in self.folder.glob("*/script.log"):
            size = path.stat().st_size
            if size <= self.at.setdefault(path, 0):
                continue
            with path.open("rb") as f:
                f.seek(self.at[path])
                data = f.read()
            end = data.rfind(b"\n") + 1
            self.at[path] += end
            for line in data[:end].splitlines():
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
