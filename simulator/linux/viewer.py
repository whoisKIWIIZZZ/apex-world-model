"""把所有客户端的画面放在一个网页上，并可用键鼠接管任意一个。

    python viewer.py <帧目录>              监听 <帧目录>/view.sock
    ssh -N -L 37200:<帧目录>/view.sock t22  然后在 Mac 打开 http://127.0.0.1:37200/
    只看不控制（训练时用这个）：http://127.0.0.1:37200/watch

用 Unix socket 而不是 TCP 端口，共享服务器上的其他用户无法访问。
"""

import io
import json
import os
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from clients import Client

FOLDER = Path(sys.argv[1])
SLOTS = 9
WATCH = """<!doctype html><meta charset="utf-8"><title>双人对战直播</title>
<style>body{margin:0;background:#111;display:grid;place-items:center;height:100vh}
img{width:100vw}</style><img src="/stream" alt="双人对战直播">""".encode()
PAGE = (Path(__file__).parent / "viewer.html").read_bytes()

try:
    import cv2

    def jpeg(image, quality):
        flag = [cv2.IMWRITE_JPEG_QUALITY, quality]
        return cv2.imencode(".jpg", image[..., ::-1], flag)[1].tobytes()
except ImportError:
    from PIL import Image

    def jpeg(image, quality):
        out = io.BytesIO()
        Image.fromarray(image).save(out, "JPEG", quality=quality)
        return out.getvalue()


watch = {n: Client(str(FOLDER), n) for n in range(1, SLOTS + 1)}
pads = {n: (Client(str(FOLDER), n), threading.Lock()) for n in watch}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def address_string(self):
        return "local"

    def log_message(self, *args):
        pass

    def reply(self, body: bytes, kind: str, code=200, **headers):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), str(value))
        self.end_headers()
        self.wfile.write(body)

    def json(self, value, code=200):
        self.reply(json.dumps(value).encode(), "application/json", code)

    def do_GET(self):
        url = urlparse(self.path)
        args = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            self.reply(PAGE, "text/html; charset=utf-8")
        elif url.path == "/watch":
            self.reply(WATCH, "text/html; charset=utf-8")
        elif url.path == "/stream":
            self.stream(args)
        elif url.path == "/slots":
            self.json([n for n, c in watch.items() if c.path.exists()])
        elif url.path == "/frame":
            try:
                client = watch[int(args["slot"])]
                number, stamp, image = client.frames.read(
                    int(args.get("after", 0)), timeout=1.5
                )
                quality = min(95, max(20, int(args.get("q", 70))))
                self.reply(
                    jpeg(image, quality), "image/jpeg",
                    X_Seq=number, X_Stamp=stamp,
                )  # fmt: skip
            except (KeyError, ValueError, OSError, TimeoutError) as exc:
                self.json({"error": str(exc)}, 503)
        else:
            self.json({"error": "not found"}, 404)

    def stream(self, args):
        """只读直播：一、二号画面左右拼接，单条连接连续推送，不逐帧往返。"""
        import numpy as np

        pause = 1 / min(60, max(1, int(args.get("fps", 30))))
        quality = min(95, max(20, int(args.get("q", 60))))
        clients = [Client(str(FOLDER), n) for n in (1, 2)]
        self.send_response(200)
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=frame"
        )
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True
        due = time.monotonic()
        try:
            while True:
                try:
                    images = [
                        c.frames.read(size=(640, 360), timeout=1)[2]
                        for c in clients
                    ]
                except (OSError, ValueError, TimeoutError):
                    time.sleep(1)  # 客户端正在重启
                    continue
                body = jpeg(np.hstack(images), quality)
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(body)).encode() + b"\r\n\r\n" + body + b"\r\n"
                )  # fmt: skip
                due = max(due + pause, time.monotonic())
                time.sleep(max(0.0, due - time.monotonic()))
        except OSError:
            pass  # 浏览器已关闭

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        # 要求 JSON 类型，其他网站的页面就不能跨域向本端口发送输入。
        if (
            self.path != "/input"
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.json({"error": "not found"}, 404)
        try:
            m = json.loads(body)
            pad, lock = pads[int(m["slot"])]
            with lock:
                self.json(
                    pad.act(
                        m.get("keys", []), m.get("dx", 0),
                        m.get("dy", 0), m.get("wheel", 0),
                    )  # fmt: skip
                )
        except (KeyError, ValueError, TypeError, OSError) as exc:
            self.json({"ok": False, "error": str(exc)}, 503)


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


if __name__ == "__main__":
    path = FOLDER / "view.sock"
    path.unlink(missing_ok=True)
    os.umask(0o077)
    with Server(str(path), Handler) as server:
        print("viewer ready", path, flush=True)
        server.serve_forever()
