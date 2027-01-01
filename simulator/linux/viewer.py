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
<style>body{margin:0;background:#111;height:100vh;display:flex;flex-direction:column;overflow:hidden}
#grid{flex:1;min-height:0;display:grid;gap:4px}
#grid img{width:100%;height:100%;object-fit:contain;min-width:0;min-height:0;cursor:zoom-in}
#idle{position:fixed;inset:0;display:none;place-items:center;pointer-events:none;
font:900 16vw system-ui;color:#ff3b30;text-shadow:0 0 .08em #000,0 0 .2em #000}
#who{padding:8px 14px;background:#000;color:#ddd;font:16px system-ui}
b{color:#ff3b30}</style><div id="grid"></div><div id="idle">没开始训</div><div id="who"></div>
<script>
// ?train=0：这个房间不训练，不显示大字。点画面放大，再点还原。
const train=new URLSearchParams(location.search).get("train")!=="0";
let slots=[],big=0,key="";
function draw(){
 const show=big?[big]:slots,now=show.join();if(now===key)return;key=now;
 grid.querySelectorAll("img").forEach(i=>{i.onerror=null;i.src=""});grid.replaceChildren();
 // 选画面最大的排法
 let best=1,size=0;
 for(let c=1;c<=show.length;c++){const r=Math.ceil(show.length/c),w=Math.min(innerWidth/c,(innerHeight-40)/r*16/9);if(w>size){size=w;best=c}}
 grid.style.gridTemplateColumns="repeat("+best+",minmax(0,1fr))";
 grid.style.gridAutoRows="minmax(0,1fr)";
 for(const n of show){const i=new Image,url="/stream?slot="+n+"&w="+(show.length>4?640:1280)+"&q="+(big?90:80);
  i.onerror=()=>setTimeout(()=>{if(i.isConnected)i.src=url+"&t="+Date.now()},2000);
  i.onclick=()=>{big=big?0:n;draw()};i.src=url;grid.append(i)}
}
addEventListener("resize",()=>{key="";draw()});
async function tick(){let t;try{const s=await(await fetch("/status")).json();
slots=s.clients.map(c=>c.slot);if(big&&!slots.includes(big))big=0;draw();
idle.style.display=s.training||!train?"none":"grid";
t=(train?(s.training?"训练中":"<b>没在训练</b>")+" · ":"")+(slots.length?s.clients.map(c=>c.alive?c.slot+" 号在线":"<b>"+c.slot+" 号已掉线</b>").join(" · "):"<b>没有客户端</b>")+" · 点画面放大"}
catch{idle.style.display=train?"grid":"none";t="<b>连不上服务器</b>"}who.innerHTML=t}
tick();setInterval(tick,2000);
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
        """只读直播：一个客户端一条连接，连续推送；掉线时变黑。"""
        import numpy as np

        try:
            client = watch[int(args["slot"])]
            pause = 1 / min(60, max(1, int(args.get("fps", 30))))
            quality = min(95, max(20, int(args.get("q", 80))))
            wide = min(1280, max(160, int(args.get("w", 1280))))
        except (KeyError, ValueError) as exc:
            return self.json({"error": str(exc)}, 400)
        size = (wide, wide * 9 // 16)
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
                    if frame_age(client) > ALIVE:
                        raise TimeoutError
                    # 原尺寸不缩放，保持清晰。
                    image = client.frames.read(size=None if wide == 1280 else size, timeout=0.2)[2]
                except (OSError, ValueError, TimeoutError):
                    image = np.zeros((size[1], size[0], 3), np.uint8)
                body = jpeg(image, quality)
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
