"""训练端（Linux 宿主）同时控制多个客户端：共享内存取帧，Unix socket 送键鼠。

    from clients import Client
    a, b = Client(DIR, 1), Client(DIR, 2)
    number, stamp, image = a.frames.read(after=0)
    a.act(["W", "LSHIFT"], dx=40)
"""

import json
import socket
from pathlib import Path

from frames_shm import Frames


def program(slot: int) -> str:
    """layer 用客户端程序目录名给帧文件命名。"""
    return "R5C-S31" if slot == 1 else f"client-{slot}"


class Client:
    def __init__(self, folder: str, slot: int):
        self.folder, self.slot = Path(folder), slot
        self._frames = self._link = None

    @property
    def path(self) -> Path:
        return self.folder / (program(self.slot) + ".shm")

    @property
    def frames(self) -> Frames:
        # 客户端重启后帧文件会重建，按 inode 判断是否需要重新打开。
        inode = self.path.stat().st_ino
        if self._frames is None or self._frames[0] != inode:
            self._frames = inode, Frames(str(self.path))
        return self._frames[1]

    def act(self, keys=(), dx=0, dy=0, wheel=0) -> dict:
        message = dict(
            slot=self.slot, keys=list(keys), dx=dx, dy=dy, wheel=wheel
        )
        if self._link is None:
            link = socket.socket(socket.AF_UNIX)
            link.settimeout(6)
            link.connect(str(self.folder / "input.sock"))
            self._link = link.makefile("rwb")
        try:
            self._link.write(json.dumps(message).encode() + b"\n")
            self._link.flush()
            return json.loads(self._link.readline())
        except (OSError, ValueError):
            self._link = None
            raise
