"""把所有客户端的画面放在一个网页上，并可用键鼠接管任意一个。

    python viewer.py <帧目录> [socket]     默认监听 <帧目录>/view.sock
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
SLOTS = 60
ALIVE = 3.0  # 超过这么多秒没有新画面算掉线
BEAT = 30.0  # 训练程序每秒左右碰一次 training 文件；超过这么久没碰算没在训练
WATCH = """<!doctype html><meta charset="utf-8"><title>R5C 直播</title>
<style>body{margin:0;background:#111;height:100vh;display:grid;place-items:center;overflow:hidden}
img{max-width:100vw;max-height:100vh}
#idle{position:fixed;inset:0;display:none;place-items:center;pointer-events:none;
font:900 16vw system-ui;color:#ff3b30;text-shadow:0 0 .08em #000,0 0 .2em #000}
#who{position:fixed;left:0;right:0;bottom:0;padding:8px 14px;background:#000a;color:#ddd;font:16px system-ui}
b{color:#ff3b30}</style><img src="/stream" alt="直播"><div id="idle">没开始训</div><div id="who"></div>
<script>
async function tick(){let t;try{const s=await(await fetch("/status")).json();
idle.style.display=s.training?"none":"grid";
t=(s.training?"训练中":"<b>没在训练</b>")+" · "+(s.clients.length?s.clients.map(c=>c.alive?c.slot+" 号在线":"<b>"+c.slot+" 号已掉线</b>").join(" · "):"<b>没有客户端</b>")}
catch{idle.style.display="grid";t="<b>连不上服务器</b>"}who.innerHTML=t}
tick();setInterval(tick,2000);
// 直播断开后自动重连。
document.querySelector("img").onerror=e=>setTimeout(()=>e.target.src="/stream?"+Date.now(),2000);
</script>""".encode()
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


def frame_age(client):
    """最新画面距今多少秒。"""
    head = client.frames
    return time.monotonic() - head.stamp() / 1e9


def status():
    rows = []
    for n, c in watch.items():
        if c.path.exists():
            try:
                alive = frame_age(c) < ALIVE
            except (OSError, ValueError):
                alive = False
            rows.append(dict(slot=n, alive=alive))
    try:
        training = time.time() - (FOLDER / "training").stat().st_mtime < BEAT
    except OSError:
        training = False
    return dict(training=training, clients=rows)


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
        elif url.path == "/status":
            self.json(status())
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
        """只读直播：所有客户端拼成网格，单条连接连续推送；掉线的位置留黑。"""
        import numpy as np

        pause = 1 / min(60, max(1, int(args.get("fps", 30))))
        quality = min(95, max(20, int(args.get("q", 60))))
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
                images = []
                for c in watch.values():
                    if not c.path.exists():
                        continue
                    try:
                        if frame_age(c) > ALIVE:
                            raise TimeoutError
                        images.append(c.frames.read(size=(640, 360), timeout=0.2)[2])
                    except (OSError, ValueError, TimeoutError):
                        images.append(np.zeros((360, 640, 3), np.uint8))
                if not images:
                    images.append(np.zeros((360, 640, 3), np.uint8))
                wide = int(np.ceil(len(images) ** 0.5))
                images += [np.zeros((360, 640, 3), np.uint8)] * (-len(images) % wide)
                rows = [np.hstack(images[i : i + wide]) for i in range(0, len(images), wide)]
                body = jpeg(np.vstack(rows), quality)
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
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else FOLDER / "view.sock"
    path.unlink(missing_ok=True)
    os.umask(0o077)
    with Server(str(path), Handler) as server:
        print("viewer ready", path, flush=True)
        server.serve_forever()
