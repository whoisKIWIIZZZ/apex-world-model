import ctypes as c
import time
from collections import deque
from ctypes import wintypes as w
from dataclasses import dataclass

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from game_window import Game, USER


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    keys: list[str] = Field(default_factory=list, max_length=8)
    ms: int = Field(default=80, ge=16, le=5000)
    dx: int = Field(default=0, ge=-4096, le=4096)
    dy: int = Field(default=0, ge=-4096, le=4096)
    wheel: int = Field(default=0, ge=-8, le=8)


class Slide(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    run_ms: int = Field(ge=100, le=3000)
    crouch_ms: int = Field(ge=50, le=2000)


class Keyboard(c.Structure):
    _fields_ = [
        ("key", w.WORD),
        ("scan", w.WORD),
        ("flags", w.DWORD),
        ("time", w.DWORD),
        ("extra", c.c_size_t),
    ]


class Mouse(c.Structure):
    _fields_ = [
        ("x", w.LONG),
        ("y", w.LONG),
        ("data", w.DWORD),
        ("flags", w.DWORD),
        ("time", w.DWORD),
        ("extra", c.c_size_t),
    ]


class Payload(c.Union):
    _fields_ = [("key", Keyboard), ("mouse", Mouse)]


class Event(c.Structure):
    _fields_ = [("kind", w.DWORD), ("payload", Payload)]


USER.SendInput.argtypes = (w.UINT, c.POINTER(Event), c.c_int)
USER.SendInput.restype = w.UINT
USER.MapVirtualKeyW.argtypes = (w.UINT, w.UINT)
USER.MapVirtualKeyW.restype = w.UINT

KEYS = {k: ord(k) for k in "WASDQXREGFCBHZV123456789"}
KEYS.update(LSHIFT=0xA0, LCTRL=0xA2, SPACE=0x20, CAPSLOCK=0x14)
# 虚拟键、按下标志、释放标志、侧键编号。
BUTTONS = {
    "MOUSE1": (1, 0x02, 0x04, 0),
    "MOUSE2": (2, 0x08, 0x10, 0),
    "MOUSE3": (4, 0x20, 0x40, 0),
    "MOUSE4": (5, 0x80, 0x100, 1),
    "MOUSE5": (6, 0x80, 0x100, 2),
}
VIRTUAL_KEYS = KEYS | {name: spec[0] for name, spec in BUTTONS.items()}


def send(payload: Payload, kind: int = 0) -> None:
    event = Event(kind, payload)
    if USER.SendInput(1, c.byref(event), c.sizeof(event)) != 1:
        raise HTTPException(503, "Windows 拒绝了游戏输入")


def button(name: str, down: bool) -> None:
    if name in BUTTONS:
        _, press, release, data = BUTTONS[name]
        send(
            Payload(mouse=Mouse(0, 0, data, press if down else release, 0, 0))
        )
    else:
        scan = USER.MapVirtualKeyW(KEYS[name], 0)
        flags = 0x08 if down else 0x0A
        send(Payload(key=Keyboard(0, scan, flags, 0, 0)), 1)


@dataclass
class Phase:
    keys: tuple[str, ...]
    action: Action
    start: float = 0.0
    sent_x: int = 0
    sent_y: int = 0


class Controls:
    def __init__(self, game: Game, bindings: dict[str, str], slide: Slide):
        self.game = game
        self.bindings = bindings
        self.slide = slide
        self.held: list[str] = []
        self.plan: deque[Phase] = deque()
        self.command = 0
        self.status = "idle"
        self.hwnd = 0
        if not set(bindings.values()) <= VIRTUAL_KEYS.keys():
            raise ValueError("controls.toml 包含不支持的键位")
        required = {"forward", "back", "left", "right", "sprint", "crouch"}
        if len({bindings[name] for name in required}) != len(required):
            raise ValueError("移动、冲刺和蹲下需要独立键位")

    def phase(self, action: Action) -> Phase:
        keys = dict.fromkeys(self.bindings.get(k, k) for k in action.keys)
        if not keys.keys() <= VIRTUAL_KEYS.keys():
            raise HTTPException(422, "只接受已配置的游戏动作或物理键名")
        for a, b in (("forward", "back"), ("left", "right")):
            if self.bindings[a] in keys and self.bindings[b] in keys:
                del keys[self.bindings[a]], keys[self.bindings[b]]
        return Phase(tuple(keys), action)

    def report(self) -> dict:
        return {
            "id": self.command,
            "status": self.status,
            "held": self.held.copy(),
        }

    def lift(self, keep: tuple[str, ...] = ()) -> None:
        # 单个抬键失败时继续释放其余按键，保留失败键以供再次释放。
        error = None
        for key in reversed(self.held.copy()):
            if key not in keep:
                try:
                    button(key, False)
                    self.held.remove(key)
                except HTTPException as exc:
                    error = exc
        if error:
            raise error

    def release(self, reason: str = "released") -> dict:
        self.plan.clear()
        self.status = reason
        self.lift()
        return self.report()

    def begin(self, phase: Phase, now: float) -> None:
        self.game.require(self.hwnd)
        for key in phase.keys:
            if key not in self.held and self.game.pressed(VIRTUAL_KEYS[key]):
                raise HTTPException(409, f"{key} 正由玩家按住")
        self.lift(phase.keys)
        for key in phase.keys:
            if key not in self.held:
                self.game.require(self.hwnd)
                button(key, True)
                self.held.append(key)
        if phase.action.wheel:
            self.game.require(self.hwnd)
            send(
                Payload(
                    mouse=Mouse(0, 0, phase.action.wheel * 120, 0x0800, 0, 0)
                )
            )
        phase.start = now

    def start(self, *actions: Action) -> dict:
        phases = deque(self.phase(action) for action in actions)
        self.hwnd = self.game.require()
        self.command += 1
        self.plan = phases
        self.status = "running"
        try:
            self.begin(phases[0], time.monotonic())
        except HTTPException:
            self.release("interrupted")
            raise
        return self.report()

    def start_slide(self) -> dict:
        return self.start(
            Action(keys=["forward", "sprint"], ms=self.slide.run_ms),
            Action(
                keys=["forward", "sprint", "crouch"], ms=self.slide.crouch_ms
            ),
        )

    def tick(self) -> None:
        if not self.plan:
            if self.held:
                self.lift()
            return
        self.game.require(self.hwnd)
        phase = self.plan[0]
        now = time.monotonic()
        # 用累计位移取整之差发送鼠标增量，避免分帧后小位移丢失。
        fraction = min(1.0, (now - phase.start) * 1000 / phase.action.ms)
        x = round(phase.action.dx * fraction)
        y = round(phase.action.dy * fraction)
        if (x, y) != (phase.sent_x, phase.sent_y):
            send(
                Payload(
                    mouse=Mouse(
                        x - phase.sent_x, y - phase.sent_y, 0, 0x2001, 0, 0
                    )
                )
            )
            phase.sent_x, phase.sent_y = x, y
        if fraction == 1.0:
            self.plan.popleft()
            if self.plan:
                self.begin(self.plan[0], now)
            else:
                self.release("completed")
