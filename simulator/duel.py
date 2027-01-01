"""双人对战的 Windows 端：控制两个附加客户端，并把两路画面和状态发给训练端。

两个客户端都由 second_client.py 启动，不需要在前台；启动器登录的主客户端不受影响。
须在登录用户的桌面会话内运行（窗口取帧的要求）。
"""

import argparse
import ctypes
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import cv2
from windows_capture import WindowsCapture

sys.path.insert(0, str(Path(__file__).resolve().parent / "rl"))
from duel_scene import DuelScene  # noqa: E402
from duel_task import ACTIONS, DEADLINE, DEGREES, HORIZON, finished  # noqa: E402
from second_client import Console  # noqa: E402

KEYS = dict(
    forward="forward", back="backward", left="moveleft", right="moveright",
    sprint="speed", jump="jump", crouch="duck",
    attack="attack", reload="reload",
)
STEP = 0.15
CHECK_EVERY = 25  # 每隔多少回合用实弹复查友军伤害
# 实测水平视场角 1.869 弧度（4:3），训练端对应 R5C_FOCAL=106.4。
FOV = "cl_fovScale 1.55"


def window_of(pid):
    user = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(wintypes.HWND(hwnd)):
            box = wintypes.RECT()
            user.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(box))
            if box.right >= 640:
                found.append(hwnd)
        return True

    user.EnumWindows(visit, 0)
    if len(found) != 1:
        raise RuntimeError(f"进程 {pid} 的游戏窗口数量为 {len(found)}")
    return found[0]


def client_box(hwnd):
    """客户区在取帧图像中的位置：WGC 的窗口画面带标题栏和边框。"""
    user, dwm = ctypes.windll.user32, ctypes.windll.dwmapi
    handle = wintypes.HWND(hwnd)
    frame, client, corner = wintypes.RECT(), wintypes.RECT(), wintypes.POINT()
    # DWMWA_EXTENDED_FRAME_BOUNDS：不含阴影的窗口外框，与 WGC 图像一致。
    if dwm.DwmGetWindowAttribute(handle, 9, ctypes.byref(frame), 16):
        raise RuntimeError("无法读取窗口外框")
    user.GetClientRect(handle, ctypes.byref(client))
    user.ClientToScreen(handle, ctypes.byref(corner))
    return corner.x - frame.left, corner.y - frame.top, client.right, client.bottom


class View:
    """持续保存一个游戏窗口的最新画面；只绑定该窗口，不抓显示器。"""

    def __init__(self, pid):
        self.ready = threading.Condition()
        self.image, self.stamp, self.closed = None, 0, False
        # 按物理像素计算窗口位置，否则缩放比例不是 100% 时裁剪会偏。
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        hwnd = window_of(pid)
        x, y, w, h = client_box(hwnd)
        print(f"PID {pid} 客户区 {w}x{h}，偏移 ({x},{y})", flush=True)
        capture = WindowsCapture(
            window_hwnd=hwnd,
            cursor_capture=False,
            minimum_update_interval=16,
        )

        @capture.event
        def on_frame_arrived(frame, control):
            image = cv2.resize(
                frame.frame_buffer[y : y + h, x : x + w],
                (384, 216),
                interpolation=cv2.INTER_AREA,
            )
            with self.ready:
                self.image, self.stamp = image, time.time_ns()
                self.ready.notify_all()

        @capture.event
        def on_closed():
            with self.ready:
                self.closed = True
                self.ready.notify_all()

        self.control = capture.start_free_threaded()

    def after(self, stamp):
        with self.ready:
            if not self.ready.wait_for(
                lambda: self.closed or self.stamp > stamp, 2.0
            ) or self.closed:
                raise RuntimeError("游戏窗口没有产生新画面")
            image, taken = self.image, self.stamp
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise RuntimeError("图像编码失败")
        return data.tobytes(), taken


class Fighter:
    def __init__(self, work, index):
        sessions = sorted((work / "logs").glob(f"*client{index}/client-native.json"))
        if not sessions:
            raise RuntimeError(f"没有找到附加客户端 {index} 的会话")
        info = json.loads(sessions[-1].read_text("utf-8"))
        self.name = info["player"]
        self.console = Console(info["console"])
        self.view = View(info["pid"])
        self.held = set()
        self.console.send(FOV)
        time.sleep(0.05)

    def press(self, names):
        keys = {KEYS[n] for n in names if n in KEYS}
        line = [f"-{k}" for k in sorted(self.held - keys)]
        line += [f"+{k}" for k in sorted(keys - self.held)]
        if line:
            self.console.send(*line)
        self.held = keys


class Duel:
    def __init__(self, query, work, indices, leader):
        self.fighters = [Fighter(work, i) for i in indices]
        self.scene = DuelScene(query, [f.name for f in self.fighters])
        self.leader = leader
        self.number = self.round = 0
        self.index = HORIZON

    def damage_test(self):
        """双方互射约 0.5 秒，返回各自受到的伤害。"""
        self.release()
        self.scene.reset(0)
        time.sleep(0.5)
        self.scene.face_off()
        time.sleep(0.5)
        for fighter in self.fighters:
            fighter.press(("attack",))
        time.sleep(0.5)
        self.release()
        time.sleep(0.2)
        return [s["taken"] for s in self.scene.read()]

    def ensure_damage(self):
        # 设置状态无法读取，靶场菜单也可能随时改动它，所以用实弹确认。
        for attempt in range(4):
            taken = self.damage_test()
            print(f"友军伤害检查：双方受到 {taken}", flush=True)
            if all(taken):
                return
            # 只有一方为零多半是没打中，重测即可；都为零才切换。
            if not any(taken):
                self.scene.toggle_friendly_fire(self.leader)
                time.sleep(0.8)
        raise RuntimeError("双方无法互相造成伤害，停止训练")

    def release(self):
        for fighter in self.fighters:
            # 直接发送全部松开，不依赖已记录的按键状态。
            fighter.console.send(*(f"-{k}" for k in ("forward", "backward", "moveleft", "moveright", "attack")))
        time.sleep(0.05)
        for fighter in self.fighters:
            fighter.console.send(*(f"-{k}" for k in ("speed", "jump", "duck", "reload")))
            fighter.held = set()
        time.sleep(0.05)

    def packet(self, row, mark):
        shots = [f.view.after(mark) for f in self.fighters]
        self.number += 1
        row.update(
            frame=self.number,
            sizes=[len(s[0]) for s in shots],
            captured_ns=[s[1] for s in shots],
        )
        return row, b"".join(s[0] for s in shots)

    def reset(self):
        if self.round % CHECK_EVERY == 0:
            self.ensure_damage()
        self.release()
        self.round += 1
        swap = self.round % 2
        self.scene.reset(swap)
        time.sleep(0.7)  # 等待收枪、落地和客户端视角同步
        states = self.scene.read()
        for s in states:
            if not s["alive"] or s["hits"] or s["clip"] <= 0:
                raise RuntimeError(f"对战初始状态异常：{s}")
        self.start = states[0]["time"]
        self.index = 0
        return self.packet(
            dict(states=states, swap=swap, done=False), time.time_ns()
        )

    def step(self, actions):
        if self.index >= HORIZON or len(actions) != 2:
            raise ValueError("动作数量不符或回合已结束")
        began = time.perf_counter()
        turns = []
        for fighter, action in zip(self.fighters, actions):
            move, dx, dy, key = (h[i] for h, i in zip(ACTIONS, action))
            fighter.press((*move, key))
            turns.append((-dx * DEGREES, dy * DEGREES))
        self.scene.turn(turns)
        time.sleep(max(0.0, STEP - 0.05 - (time.perf_counter() - began)))
        states = self.scene.read()
        mark = time.time_ns()
        self.index += 1
        done = finished(self.start, states, self.index)
        row = dict(states=states, done=done)
        packet = self.packet(row, mark)
        row["step_ms"] = round((time.perf_counter() - began) * 1000, 1)
        if done:
            self.index = HORIZON
            self.release()
        return packet

    def serve(self, command):
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc:
            if not proc.stdout.readline().strip():
                raise RuntimeError("无法连接训练端")
            print("已连接训练端", flush=True)
            for line in proc.stdout:
                msg = json.loads(line)
                if msg["op"] == "close":
                    return
                if msg["op"] == "reset":
                    row, images = self.reset()
                elif msg["op"] == "step":
                    row, images = self.step(msg["actions"])
                elif msg["op"] == "idle":
                    self.release()
                    continue
                else:
                    raise ValueError("未知请求")
                proc.stdin.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
                proc.stdin.write(images)
                proc.stdin.flush()
            raise ConnectionError("训练端已断开")

    def close(self):
        self.release()
        for fighter in self.fighters:
            fighter.view.control.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="双人对战桥接")
    p.add_argument("--work", type=Path, default=Path("C:/r5c-clients"))
    p.add_argument("--clients", type=int, nargs=2, default=(2, 3))
    p.add_argument("--leader", required=True, help="启动器登录的玩家名（队长）")
    p.add_argument("command", nargs="+", help="连接训练端的命令")
    args = p.parse_args()
    sys.path.insert(0, str(Path(os.environ["R5C_ROOT"]) / ".r5c/runtime/relay"))
    query = importlib.import_module("local_server_query").query
    duel = Duel(query, args.work, args.clients, args.leader)
    try:
        duel.serve(args.command)
    finally:
        duel.close()
