import importlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from client import Player
from rl.actions import ACTIONS, DEADLINE, HORIZON
from scene import RANGE, Scene

ROOT = Path(os.environ["R5C_ROOT"])
sys.path.insert(0, str(ROOT / ".r5c/runtime/relay"))
query = importlib.import_module("local_server_query").query
TRAINER = os.environ.get("R5C_TRAINER", "range-trainer")


class Arena:
    def __init__(self, player):
        self.player = player
        self.bindings = player.request("config")["bindings"]
        self.handle = self.guard()["handle"]
        self.scene = Scene(
            query, self.handle, shared=os.environ.get("R5C_SHARED") == "1"
        )
        self.rng = random.Random(42)
        self.index = HORIZON
        self.episode = 0
        self.stamp = 0

    def guard(self):
        state = self.player.state()
        if (
            not state["foreground"]
            or not state["alive"]
            or state["map"] != RANGE
        ):
            raise RuntimeError("需要前台靶场中的存活角色")
        return state

    def frame(self, result, cmd=None):
        meta, image = self.player.observation()
        if cmd is not None and (
            meta["input_id"] != cmd["id"]
            or meta["input_status"] not in ("running", "completed")
        ):
            raise RuntimeError("动作被接管或中断")
        if meta["captured_at_ns"] <= self.stamp:
            raise RuntimeError("游戏画面未更新")
        self.stamp = meta["captured_at_ns"]
        result.update(meta)
        return result, image

    def sample(self):
        start = time.time_ns()
        state = self.scene.sample()
        return dict(
            state=state, query_started_ns=start, received_ns=time.time_ns()
        )

    def reset(self):
        self.player.request("release", {})
        if self.guard()["handle"] != self.handle:
            raise RuntimeError("真人实体已改变")
        offset = self.rng.randint(-18, 18)
        meta = self.scene.reset(offset)
        self.episode += 1
        # 等待新拾取物和收枪动作，随后以服务端时间开始计时。
        time.sleep(0.45)
        row = self.sample()
        s = row["state"]
        if not (
            s["ground"]
            and s["alive"]
            and s["loot"]
            and not s["picked"]
            and s["hp"] == s["shield"] == 100
        ):
            raise RuntimeError(f"靶场初始状态异常: {s}")
        self.start = s["time"]
        self.picked = False
        self.index = 0
        print(
            f"episode {self.episode} | slot={meta['slot']} offset={offset}",
            flush=True,
        )
        row.update(offset=offset, done=False, **meta)
        return self.frame(row)

    def step(self, action):
        if (
            self.index >= HORIZON
            or len(action) != len(ACTIONS)
            or any(
                type(i) is not int or not 0 <= i < len(head)
                for head, i in zip(ACTIONS, action)
            )
        ):
            raise ValueError("动作越界或回合已结束")
        move, dx, dy, key = (head[i] for head, i in zip(ACTIONS, action))
        keys = [self.bindings[k] for k in move]
        # 拾枪前屏蔽开火与换弹，拾枪后屏蔽交互，避免意外更换已有武器。
        if key and (key == "interact") != self.picked:
            keys.append(self.bindings[key])
        submitted = time.time_ns()
        cmd = self.player.request(
            "input", dict(keys=keys, ms=150, dx=dx, dy=dy)
        )
        acknowledged = time.time_ns()
        self.index += 1
        time.sleep(0.045)
        row = self.sample()
        s = row["state"]
        if self.picked and not s["picked"]:
            raise RuntimeError("训练武器已被切换或丢弃")
        self.picked = s["picked"]
        done = (
            not s["alive"]
            or s["time"] - self.start >= DEADLINE
            or self.index == HORIZON
        )
        row.update(
            keys=keys,
            dx=dx,
            dy=dy,
            done=done,
            submitted_ns=submitted,
            acknowledged_ns=acknowledged,
            loop_ms=round((acknowledged - self.stamp) / 1e6, 3),
        )
        packet = self.frame(row, cmd)
        if done:
            self.index = HORIZON
            self.player.request("release", {})
        return packet

    def drive(self):
        # Windows 主动连接 Linux，SSH 密钥在训练端限制为单个 Unix socket。
        with subprocess.Popen(
            [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=8",
                "-oControlPath=none",
                TRAINER,
                "bash apex-world-model/simulator/rl/connect.sh",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            if proc.stdout.readline().strip() != b"R5C/1":
                raise RuntimeError("请检查训练端的受限 SSH 命令和监听状态")
            print("已连接训练端", flush=True)
            for line in proc.stdout:
                msg = json.loads(line)
                if msg["op"] == "close":
                    return
                if msg["op"] == "preview":
                    row, image = self.frame({})
                elif msg["op"] == "reset":
                    row, image = self.reset()
                elif msg["op"] == "step":
                    row, image = self.step(msg["action"])
                else:
                    raise ValueError("未知请求")
                proc.stdin.write(
                    json.dumps(row, separators=(",", ":")).encode() + b"\n"
                )
                proc.stdin.write(image)
                proc.stdin.flush()
            raise ConnectionError("训练端已断开")

    def close(self):
        if self.episode:
            self.player.request("release", {})
            if self.guard()["handle"] == self.handle:
                self.scene.clear()


if __name__ == "__main__":
    with Player() as player:
        arena = Arena(player)
        try:
            arena.drive()
        finally:
            arena.close()
