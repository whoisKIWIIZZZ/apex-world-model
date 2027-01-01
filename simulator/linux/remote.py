"""让 Linux 沙箱里的客户端加入另一台机器（Windows）上正在运行的服务端。

三个角色经标准输入输出和 Unix socket 串起来，中间用 ssh 连接：
    mkfifo p; ssh <windows> python remote.py server <p | ssh <linux> python3 remote.py hub <目录> >p
    沙箱内：python3 remote.py sandbox <目录>
server 连本机的游戏端口（UDP）和脚本接口（TCP）。脚本接口的密钥只在 server 端读取并代填，
不会发到别的机器。hub 的 socket 只有本用户可以访问。
"""

import glob
import os
import queue
import socket
import struct
import sys
import threading
from pathlib import Path

GAME, SCRIPT = 37132, 37019
GAME_PORT, SCRIPT_PORT = 37232, 37219  # 沙箱内供附加客户端使用
HEAD = struct.Struct(">cIH")  # 类型、连接编号、长度
# 类型：U 新的游戏连接，u 一个数据报；S 新的脚本连接，s 一段数据；x 关闭；. 探测往返时间


class Pipe:
    """标准输入输出上的多路复用。写由单独线程完成，任何一方卡住都不会互相等待。"""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.out = queue.Queue()
        threading.Thread(target=self.flush, daemon=True).start()

    def send(self, kind, number, data=b""):
        self.out.put(HEAD.pack(kind, number, len(data)) + data)

    def flush(self):
        while True:
            self.writer.write(self.out.get())
            self.writer.flush()

    def read(self):
        head = self.reader.read(HEAD.size)
        if len(head) < HEAD.size:
            return None
        kind, number, size = HEAD.unpack(head)
        return kind, number, self.reader.read(size)


def fill_key(data, key):
    """把客户端发来的认证行换成本机密钥。"""
    line, mark, rest = data.partition(b"\n")
    if not line.startswith(b"AUTH ") or not mark:
        raise ValueError("脚本接口的第一行必须是认证")
    return b"AUTH " + key + b"\n" + rest


def server():
    found = glob.glob("C:/*/.r5c/server/platform/agentlink.token")
    if len(found) != 1:
        raise SystemExit(f"找到 {len(found)} 个服务端目录")
    pipe, links, fresh = Pipe(sys.stdin.buffer, sys.stdout.buffer), {}, set()

    def pump(number, link, kind):
        try:
            while data := link.recv(65535 if kind == b"u" else 32768):
                pipe.send(kind, number, data)
        except OSError:
            pass
        pipe.send(b"x", number)

    while frame := pipe.read():
        kind, number, data = frame
        if kind == b".":
            pipe.send(b".", number, data)
        elif kind in b"US":
            try:
                if kind == b"U":
                    link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    link.connect(("127.0.0.1", GAME))
                else:
                    link = socket.create_connection(("127.0.0.1", SCRIPT), 4)
                    link.settimeout(None)
                    fresh.add(number)
            except OSError:
                pipe.send(b"x", number)
                continue
            links[number] = link
            threading.Thread(target=pump, args=(number, link, kind.lower()), daemon=True).start()
        elif number in links:
            try:
                if kind == b"x":
                    links.pop(number).close()
                    continue
                if number in fresh:
                    fresh.discard(number)
                    data = fill_key(data, Path(found[0]).read_bytes().strip())
                links[number].sendall(data)
            except (OSError, ValueError):
                links.pop(number).close()
                pipe.send(b"x", number)


def read_all(link, size):
    data = b""
    while len(data) < size:
        part = link.recv(size - len(data))
        if not part:
            return None
        data += part
    return data


def hub(folder):
    """remote-game.sock：每条连接对应一个游戏连接，数据报前加两字节长度；remote.sock：脚本接口原始数据流。"""
    os.umask(0o077)
    pipe, links = Pipe(sys.stdin.buffer, sys.stdout.buffer), {}
    count, lock = [0], threading.Lock()

    def serve(number, link, kind):
        links[number] = kind, link
        pipe.send(kind, number)
        try:
            if kind == b"U":
                while (size := read_all(link, 2)) and (data := read_all(link, *struct.unpack(">H", size))):
                    pipe.send(b"u", number, data)
            else:
                while data := link.recv(32768):
                    pipe.send(b"s", number, data)
        except OSError:
            pass
        if links.pop(number, None):
            pipe.send(b"x", number)
        link.close()

    def listen(name, kind):
        path = Path(folder) / name
        path.unlink(missing_ok=True)
        door = socket.socket(socket.AF_UNIX)
        door.bind(str(path))
        door.listen()
        while True:
            link, _ = door.accept()
            with lock:
                count[0] += 1
                number = count[0]
            threading.Thread(target=serve, args=(number, link, kind), daemon=True).start()

    for name, kind in (("remote-game.sock", b"U"), ("remote.sock", b"S")):
        threading.Thread(target=listen, args=(name, kind), daemon=True).start()
    print("hub ready", file=sys.stderr, flush=True)
    while frame := pipe.read():
        kind, number, data = frame
        if number not in links:
            continue
        sort, link = links[number]
        try:
            if kind == b"x":
                links.pop(number, None)
                link.shutdown(socket.SHUT_RDWR)
            else:
                link.sendall(struct.pack(">H", len(data)) + data if sort == b"U" else data)
        except OSError:
            links.pop(number, None)


def sandbox(folder):
    def dial(name):
        link = socket.socket(socket.AF_UNIX)
        link.connect(str(Path(folder) / name))
        return link

    def copy(a, b):
        try:
            while data := a.recv(32768):
                b.sendall(data)
        except OSError:
            pass
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def scripts():
        door = socket.create_server(("127.0.0.1", SCRIPT_PORT))
        while True:
            near, _ = door.accept()
            try:
                far = dial("remote.sock")
            except OSError:
                near.close()
                continue
            for pair in ((near, far), (far, near)):
                threading.Thread(target=copy, args=pair, daemon=True).start()

    threading.Thread(target=scripts, daemon=True).start()
    game = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    game.bind(("127.0.0.1", GAME_PORT))
    links = {}

    def back(peer, link):
        try:
            while (size := read_all(link, 2)) and (data := read_all(link, *struct.unpack(">H", size))):
                game.sendto(data, peer)
        except OSError:
            pass
        links.pop(peer, None)

    print("sandbox ready", flush=True)
    while True:
        data, peer = game.recvfrom(65535)
        try:
            if peer not in links:
                links[peer] = dial("remote-game.sock")
                threading.Thread(target=back, args=(peer, links[peer]), daemon=True).start()
            links[peer].sendall(struct.pack(">H", len(data)) + data)
        except OSError:
            links.pop(peer, None)


if __name__ == "__main__":
    role, *rest = sys.argv[1:]
    {"server": server, "hub": hub, "sandbox": sandbox}[role](*rest)
