import fcntl
import json
import os
import socket
from contextlib import contextmanager
from pathlib import Path

WORK = Path(
    os.environ.get("R5C_WORK", Path(__file__).resolve().parent / ".work")
)


class Simulator:
    def __init__(self, stream):
        self.stream = stream
        self.last_frame = 0
        self.done = True

    def _receive(self, op, **params):
        self.stream.write(json.dumps({"op": op, **params}).encode() + b"\n")
        self.stream.flush()
        header = self.stream.readline(8192)
        if not header:
            raise ConnectionError("Windows 靶场连接结束")
        row = json.loads(header)
        size = row["size"]
        if not 0 < size <= 512 * 1024 or row["frame"] <= self.last_frame:
            raise ValueError("无效的帧长度或顺序")
        image = self.stream.read(size)
        if len(image) != size:
            raise ConnectionError("游戏画面传输中断")
        self.last_frame = row["frame"]
        if op != "preview":
            self.done = row["done"]
        return row, image

    def preview(self):
        return self._receive("preview")

    def reset(self):
        return self._receive("reset")

    def step(self, action):
        if self.done:
            raise RuntimeError("调用 step 前需要 reset")
        return self._receive("step", action=action)


@contextmanager
def listen(simulator=Simulator):
    WORK.mkdir(mode=0o700, exist_ok=True)
    WORK.chmod(0o700)
    address = WORK / "simulator.sock"
    with (WORK / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if address.is_socket():
            address.unlink()
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(address))
            try:
                listener.listen(1)
                listener.settimeout(240)
                print("waiting for Windows simulator", flush=True)
                conn, _ = listener.accept()
                with conn, conn.makefile("rwb") as stream:
                    conn.settimeout(25)
                    yield simulator(stream)
                    stream.write(b'{"op":"close"}\n')
                    stream.flush()
            finally:
                address.unlink(missing_ok=True)
