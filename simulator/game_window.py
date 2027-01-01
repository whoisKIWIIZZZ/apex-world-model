import ctypes as c
import importlib
import json
import os
import sys
import time
from ctypes import wintypes as w
from pathlib import Path

import psutil
from fastapi import HTTPException

USER = c.WinDLL("user32", use_last_error=True)
USER.GetForegroundWindow.restype = w.HWND
USER.GetWindowThreadProcessId.argtypes = (w.HWND, c.POINTER(w.DWORD))
USER.GetAsyncKeyState.argtypes = (c.c_int,)
USER.GetAsyncKeyState.restype = w.SHORT
USER.GetClientRect.argtypes = (w.HWND, c.POINTER(w.RECT))
USER.IsIconic.argtypes = (w.HWND,)
USER.IsWindowVisible.argtypes = (w.HWND,)

ROOT = Path(os.environ["R5C_ROOT"])
RUNTIME = ROOT / ".r5c"
RANGE = "mp_rr_canyonlands_staging_mu1"
# 只查询当前靶场中的真人实体，HTTP 客户端不能传入脚本。
PLAYER_QUERY = """
array rows;
foreach(entity p in GetPlayerArray()) {
    if(p.IsBot()) continue;
    rows.append({name=p.GetPlayerName(),
        handle=p.GetEncodedEHandle(),alive=IsAlive(p),
        origin=p.GetOrigin(),eye=p.EyePosition(),angles=p.EyeAngles(),
        velocity=p.GetVelocity(),ground=p.IsOnGround(),
        health=p.GetHealth(),max_health=p.GetMaxHealth(),
        shield=p.GetShieldHealth(),max_shield=p.GetShieldHealthMax()});
}
AgentLink_Reply(Agent_Json({map=GetMapName(),time=Time(),players=rows}));
""".replace(
    "\n", " "
)


class Game:
    def __init__(self):
        # 多开时用 R5C_SESSION 指定客户端会话目录，见 second_client.py。
        chosen = os.environ.get("R5C_SESSION")
        session = (
            Path(chosen)
            if chosen
            else max(
                (RUNTIME / "logs").glob("20??????-??????-*"), default=None
            )
        )
        if session is None:
            raise RuntimeError("没有找到 R5C 会话，请先进入靶场")
        native = json.loads(
            (session / "client-native.json").read_text(encoding="utf-8-sig")
        )
        self.pid = int(native["pid"])
        self.process = psutil.Process(self.pid)
        self.player = os.environ.get("R5C_PLAYER") or native.get("player")
        if not Path(self.process.exe()).samefile(
            native.get("exe", ROOT / "r5apex_dx12.local.exe")
        ):
            raise RuntimeError("客户端路径不匹配")
        if abs(self.process.create_time() - native["create_time"]) > 0.001:
            raise RuntimeError("该客户端会话已经结束")
        self.route = session / "native-route-state.txt"
        self.identity = self.route.read_text(encoding="ascii").split()
        if (
            len(self.identity) != 4
            or self.identity[0] != str(self.pid)
            or self.identity[2:] != ["firingrange", "1"]
        ):
            raise RuntimeError("靶场尚未就绪")
        self.disarmed = False
        sys.path.insert(0, str(RUNTIME / "runtime/relay"))
        self.query = importlib.import_module("local_server_query").query

    @staticmethod
    def pressed(key: int) -> bool:
        return bool(USER.GetAsyncKeyState(key) & 0x8000)

    def valid(self) -> bool:
        try:
            return (
                not self.disarmed
                and self.process.is_running()
                and self.route.read_text(encoding="ascii").split()
                == self.identity
            )
        except (OSError, psutil.Error):
            return False

    def foreground(self) -> int:
        if self.disarmed:
            return 0
        hwnd = USER.GetForegroundWindow()
        pid = w.DWORD()
        if not hwnd or not USER.GetWindowThreadProcessId(hwnd, c.byref(pid)):
            return 0
        if (
            pid.value != self.pid
            or USER.IsIconic(hwnd)
            or not USER.IsWindowVisible(hwnd)
        ):
            return 0
        bounds = w.RECT()
        if (
            not USER.GetClientRect(hwnd, c.byref(bounds))
            or bounds.right < 320
            or bounds.bottom < 200
        ):
            return 0
        return hwnd

    def require(self, expected: int = 0) -> int:
        if self.pressed(0x7B):  # F12 停止本次会话
            self.disarmed = True
        hwnd = self.foreground()
        if not hwnd or (expected and hwnd != expected):
            raise HTTPException(409, "靶场已失去前台焦点或控制已停止")
        if any(self.pressed(vk) for vk in (0x12, 0x5B, 0x5C)):
            raise HTTPException(409, "请先松开 Alt 或 Windows 键")
        return hwnd

    def state(self) -> dict:
        if not self.valid():
            raise HTTPException(409, "原靶场已结束")
        started = time.time_ns()
        try:
            data = json.loads(self.query(PLAYER_QUERY)["reply"])
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise HTTPException(503, "无法读取靶场 AgentLink") from exc
        players = [
            p
            for p in data["players"]
            if self.player is None or p["name"] == self.player
        ]
        if data["map"] != RANGE or len(players) != 1 or not self.valid():
            raise HTTPException(
                409, "靶场中没有唯一匹配的真人角色，多开时请设置 R5C_PLAYER"
            )
        return {
            "map": data["map"],
            "time": data["time"],
            "query_started_ns": started,
            "received_ns": time.time_ns(),
            **players[0],
        }
