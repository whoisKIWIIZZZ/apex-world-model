"""在 Wine 内运行：把输入送进指定虚拟桌面上的游戏。

每个客户端占一个 Wine 虚拟桌面（c1、c2…），各有自己的前台窗口和光标，
因此多个客户端可以同时接收完整键鼠。协议是每行一个 JSON，返回一行 JSON：
    {"slot": 1, "keys": ["W", "MOUSE1"], "dx": 12, "dy": 0, "wheel": 0}
keys 是此刻应当按住的全部按键；超过 HOLD 秒没有新消息就自动松开。
"""

import ctypes as c
import json
import queue
import socketserver
import sys
import threading
from ctypes import wintypes as w

HOLD = 1.0
KEYS = {k: ord(k) for k in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
KEYS.update(
    LSHIFT=0xA0, LCTRL=0xA2, LALT=0xA4, SPACE=0x20, TAB=0x09,
    ESC=0x1B, ENTER=0x0D, CAPSLOCK=0x14, UP=0x26, DOWN=0x28,
    LEFT=0x25, RIGHT=0x27,
)  # fmt: skip
# 按下标志、释放标志、侧键编号。
BUTTONS = {
    "MOUSE1": (0x02, 0x04, 0),
    "MOUSE2": (0x08, 0x10, 0),
    "MOUSE3": (0x20, 0x40, 0),
    "MOUSE4": (0x80, 0x100, 1),
    "MOUSE5": (0x80, 0x100, 2),
}


class Keyboard(c.Structure):
    _fields_ = [
        ("key", w.WORD), ("scan", w.WORD), ("flags", w.DWORD),
        ("time", w.DWORD), ("extra", c.c_size_t),
    ]  # fmt: skip


class Mouse(c.Structure):
    _fields_ = [
        ("x", w.LONG), ("y", w.LONG), ("data", w.DWORD), ("flags", w.DWORD),
        ("time", w.DWORD), ("extra", c.c_size_t),
    ]  # fmt: skip


class Payload(c.Union):
    _fields_ = [("key", Keyboard), ("mouse", Mouse)]


class Event(c.Structure):
    _fields_ = [("kind", w.DWORD), ("payload", Payload)]


user = c.WinDLL("user32", use_last_error=True)
user.SendInput.argtypes = (w.UINT, c.POINTER(Event), c.c_int)
user.MapVirtualKeyW.argtypes = (w.UINT, w.UINT)
user.OpenDesktopW.argtypes = (w.LPCWSTR, w.DWORD, w.BOOL, w.DWORD)
user.OpenDesktopW.restype = w.HANDLE
user.SetThreadDesktop.argtypes = (w.HANDLE,)
user.SwitchDesktop.argtypes = (w.HANDLE,)
user.GetForegroundWindow.restype = w.HWND
user.SetForegroundWindow.argtypes = (w.HWND,)
user.GetClassNameW.argtypes = (w.HWND, w.LPWSTR, c.c_int)
user.IsWindowVisible.argtypes = (w.HWND,)
ENUM = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
user.EnumWindows.argtypes = (ENUM, w.LPARAM)


# Wine 只接受发往当前输入桌面的注入，切换和发送必须在同一把锁内完成。
input_lock = threading.Lock()


def kind(hwnd) -> str:
    text = c.create_unicode_buffer(96)
    user.GetClassNameW(hwnd, text, 96)
    return text.value


def send(payload: Payload, source: int) -> None:
    event = Event(source, payload)
    if user.SendInput(1, c.byref(event), c.sizeof(event)) != 1:
        raise c.WinError(c.get_last_error())


def button(name: str, down: bool) -> None:
    if name in BUTTONS:
        press, release, data = BUTTONS[name]
        flag = press if down else release
        send(Payload(mouse=Mouse(0, 0, data, flag, 0, 0)), 0)
    else:
        scan = user.MapVirtualKeyW(KEYS[name], 0)
        flag = 0x08 if down else 0x0A
        send(Payload(key=Keyboard(0, scan, flag, 0, 0)), 1)


class Desk(threading.Thread):
    """绑定到一个虚拟桌面的线程；user32 的桌面归属是按线程的。"""

    def __init__(self, slot: int):
        super().__init__(daemon=True)
        self.slot = slot
        self.jobs: queue.Queue = queue.Queue()
        self.held: list[str] = []
        self.desk = None

    def game(self):
        found = []

        @ENUM
        def visit(hwnd, _):
            if kind(hwnd) in ("Respawn001", "Valve001"):
                found.append(hwnd)
            return True

        user.EnumWindows(visit, 0)
        return found[0] if found else None

    def focus(self):
        hwnd = self.game()
        if hwnd and user.GetForegroundWindow() != hwnd:
            user.SetForegroundWindow(hwnd)
        return hwnd

    def apply(self, message: dict) -> dict:
        keys = list(dict.fromkeys(message.get("keys", [])))
        if unknown := set(keys) - KEYS.keys() - BUTTONS.keys():
            raise ValueError(f"未知按键 {sorted(unknown)}")
        hwnd = self.focus()
        for name in reversed(self.held.copy()):
            if name not in keys:
                button(name, False)
                self.held.remove(name)
        if not hwnd:
            return {"ok": False, "gone": True, "error": "该桌面上没有游戏窗口"}
        for name in keys:
            if name not in self.held:
                button(name, True)
                self.held.append(name)
        dx, dy = int(message.get("dx", 0)), int(message.get("dy", 0))
        if dx or dy:
            send(Payload(mouse=Mouse(dx, dy, 0, 0x01, 0, 0)), 0)
        if wheel := int(message.get("wheel", 0)):
            data = (120 * wheel) & 0xFFFFFFFF
            send(Payload(mouse=Mouse(0, 0, data, 0x800, 0, 0)), 0)
        return {
            "ok": True,
            "held": self.held.copy(),
            "focused": user.GetForegroundWindow() == hwnd,
        }

    def run(self):
        attached = False
        while True:
            try:
                message, reply = self.jobs.get(
                    timeout=HOLD if self.held else None
                )
            except queue.Empty:
                with input_lock:
                    user.SwitchDesktop(self.desk)
                    while self.held:
                        button(self.held.pop(), False)
                continue
            try:
                if not attached:
                    desk = user.OpenDesktopW(f"c{self.slot}", 0, False, 0x1FF)
                    if not desk or not user.SetThreadDesktop(desk):
                        raise RuntimeError(f"桌面 c{self.slot} 尚未创建")
                    attached, self.desk = True, desk
                with input_lock:
                    if not user.SwitchDesktop(self.desk):
                        raise c.WinError(c.get_last_error())
                    answer = self.apply(message)
                if answer.get("gone"):
                    # 客户端重启后桌面会重建；换一个线程绑定新桌面（旧线程的归属改不掉）。
                    with lock:
                        if desks.get(self.slot) is self:
                            del desks[self.slot]
                reply.put(answer)
            except Exception as exc:
                reply.put({"ok": False, "error": str(exc)})


desks: dict[int, Desk] = {}
lock = threading.Lock()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            try:
                message = json.loads(line)
                slot = int(message["slot"])
                if not 1 <= slot <= 60:
                    raise ValueError("slot 取 1–60")
                with lock:
                    if slot not in desks:
                        desks[slot] = Desk(slot)
                        desks[slot].start()
                reply: queue.Queue = queue.Queue()
                desks[slot].jobs.put((message, reply))
                answer = reply.get(timeout=5)
            except Exception as exc:
                answer = {"ok": False, "error": repr(exc)}
            self.wfile.write(json.dumps(answer).encode() + b"\n")


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    with Server(("127.0.0.1", int(sys.argv[1])), Handler) as server:
        print("input agent ready", flush=True)
        server.serve_forever()
