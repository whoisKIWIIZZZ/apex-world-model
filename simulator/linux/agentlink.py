"""在 Linux 宿主上查询沙箱内的服务端脚本接口；沙箱用 Unix socket 转发 TCP 37019。

协议和密钥文件与 R5C 自带的 local_server_query.py 相同，区别是保持同一条连接。
"""

import json
import socket
from pathlib import Path


class AgentLink:
    def __init__(self, address, token):
        self.address, self.token = str(address), Path(token)
        self.stream = None

    def connect(self):
        link = socket.socket(socket.AF_UNIX)
        link.settimeout(4)
        link.connect(self.address)
        stream = link.makefile("rwb")
        if stream.readline(65536).strip() != b"AGENTLINK 2 server":
            raise RuntimeError("服务端接口没有响应")
        stream.write(b"AUTH " + self.token.read_bytes().strip() + b"\n")
        stream.flush()
        if stream.readline(65536).strip() != b"OK":
            raise RuntimeError("服务端接口认证失败")
        return stream

    def __call__(self, code):
        if self.stream is None:
            self.stream = self.connect()
        try:
            self.stream.write(f"EVAL s31state server {code}\n".encode())
            self.stream.flush()
            line = self.stream.readline(2 * 1024 * 1024).decode("utf-8")
        except OSError:
            self.stream = None
            raise
        if not line:
            self.stream = None
            raise ConnectionError("服务端接口已断开")
        if not line.startswith("RESULT s31state ok "):
            raise RuntimeError(line)
        return json.loads(line.split(" ", 3)[3])
