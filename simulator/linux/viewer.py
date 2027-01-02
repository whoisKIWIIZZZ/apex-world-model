"""把所有客户端的画面放在一个网页上，并可用键鼠接管任意一个。

    python viewer.py <帧目录> [socket]     默认监听 <帧目录>/view.sock
    ssh -N -L 37200:<帧目录>/view.sock t22  然后在 Mac 打开 http://127.0.0.1:37200/
    只看不控制（训练时用这个）：http://127.0.0.1:37200/watch

用 Unix socket 而不是 TCP 端口，共享服务器上的其他用户无法访问。
"""

import contextlib
import fcntl
import io
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from clients import Client

FOLDER = Path(sys.argv[1])
SLOTS = 60
ALIVE = 3.0  # 超过这么多秒没有新画面算掉线
FPS, QUEUE = 60, 8  # 直播帧率；最多攒几帧再丢
# R5C_NVENC=1 用显卡的编码单元，1080p 也几乎不占 CPU。
NVENC = os.environ.get("R5C_NVENC") == "1"
CODER = (["-c:v", "h264_nvenc", "-preset", "slow", "-rc", "vbr"] if NVENC
         else ["-c:v", "libx264", "-preset", "veryfast", "-threads", "4"])  # fmt: skip
BEAT = 30.0  # 训练程序每秒左右碰一次 training 文件；超过这么久没碰算没在训练
WATCH = """<!doctype html><meta charset="utf-8"><title>R5C 直播</title>
<style>body{margin:0;background:#111;height:100vh;display:flex;flex-direction:column;overflow:hidden}
#grid{flex:1;min-height:0;display:grid;gap:4px}
#grid video{width:100%;height:100%;object-fit:contain;min-width:0;min-height:0;cursor:zoom-in}
#idle{position:fixed;inset:0;display:none;place-items:center;pointer-events:none;
font:900 16vw system-ui;color:#ff3b30;text-shadow:0 0 .08em #000,0 0 .2em #000}
#who{padding:8px 14px;background:#000;color:#ddd;font:16px system-ui}
b{color:#ff3b30}</style><div id="grid"></div><div id="idle">没开始训</div><div id="who"></div>
<script>
// ?train=0：这个房间不训练，不显示大字。点画面放大，再点还原。
const train=new URLSearchParams(location.search).get("train")!=="0";
let slots=[],big=0,key="",players=[];
// 视频先攒够 LEAD 秒再播，网速抖动时不掉帧；断流后重新攒。
const LEAD=6,MIME='video/mp4; codecs="avc1.64002a"';
function play(slot,kbps){
 const v=document.createElement("video");v.muted=true;v.playsInline=true;
 let dead=false,ctl,url;
 async function run(){
  ctl=new AbortController;const ms=new MediaSource;url=URL.createObjectURL(ms);v.src=url;
  await new Promise(r=>ms.addEventListener("sourceopen",r,{once:true}));
  const sb=ms.addSourceBuffer(MIME),idle=()=>sb.updating?new Promise(r=>sb.addEventListener("updateend",r,{once:true})):0;
  const rd=(await fetch("/video?slot="+slot+"&kbps="+kbps,{signal:ctl.signal})).body.getReader();
  for(;;){const{done,value}=await rd.read();if(done)throw Error("断流");
   await idle();sb.appendBuffer(value);await idle();
   if(!sb.buffered.length)continue;
   const end=sb.buffered.end(sb.buffered.length-1),ahead=end-v.currentTime;
   if(v.paused&&ahead>=LEAD)v.play().catch(()=>{});
   if(ahead>LEAD*4)v.currentTime=end-LEAD;
   if(v.currentTime>20&&sb.buffered.start(0)<v.currentTime-20){sb.remove(0,v.currentTime-10);await idle()}}
 }
 v.addEventListener("waiting",()=>v.pause());
 (async()=>{while(!dead){try{await run()}catch{}ctl&&ctl.abort();URL.revokeObjectURL(url);if(!dead)await new Promise(r=>setTimeout(r,2000))}})();
 v.stop=()=>{dead=true;ctl&&ctl.abort()};
 let last=0,at=performance.now();
 v.rate=()=>{const n=v.getVideoPlaybackQuality(),t=performance.now(),f=(n.totalVideoFrames-n.droppedVideoFrames-last)*1000/(t-at);
  last=n.totalVideoFrames-n.droppedVideoFrames;at=t;return v.paused?"缓冲中":Math.round(f)+" 帧"};
 return v}
function draw(){
 const show=document.hidden?[]:big?[big]:slots,now=show.join();if(now===key)return;key=now;
 players.forEach(p=>p.stop());players=[];grid.replaceChildren();
 let best=1,size=0; // 选画面最大的排法
 for(let c=1;c<=show.length;c++){const r=Math.ceil(show.length/c),w=Math.min(innerWidth/c,(innerHeight-40)/r*16/9);if(w>size){size=w;best=c}}
 grid.style.gridTemplateColumns="repeat("+best+",minmax(0,1fr))";
 grid.style.gridAutoRows="minmax(0,1fr)";
 for(const n of show){const v=play(n,Math.round(TOTAL/show.length));v.onclick=()=>{big=big?0:n;draw()};v.slot=n;players.push(v);grid.append(v)}
}
const TOTAL=+new URLSearchParams(location.search).get("kbps")||5000; // 所有画面合计的码率
addEventListener("resize",()=>{key="";draw()});
document.addEventListener("visibilitychange",draw); // 页面在后台时不占网速
async function tick(){let t;try{const s=await(await fetch("/status")).json();
slots=s.clients.map(c=>c.slot);if(big&&!slots.includes(big))big=0;draw();
idle.style.display=s.training||!train?"none":"grid";
const fps=Object.fromEntries(players.map(p=>[p.slot,p.rate()]));
t=(train?(s.training?"训练中":"<b>没在训练</b>")+" · ":"")+(slots.length?s.clients.map(c=>c.alive?c.slot+" 号 "+(fps[c.slot]||"在线"):"<b>"+c.slot+" 号已掉线</b>").join(" · "):"<b>没有客户端</b>")+" · 点画面放大"}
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
        elif url.path == "/video":
            self.video(args)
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

    def video(self, args):
        """一个客户端的 H.264 直播，固定每秒 60 帧；浏览器缓冲几秒再播。

        逐张传 JPEG 在 1.5 MB/s 的网络上只有三四帧每秒，视频编码后约小二十倍。
        """
        try:
            client = watch[int(args["slot"])]
            kbps = min(20000, max(300, int(args.get("kbps", 3000))))
            _, _, (wide, high, kind, blank) = client.frames.read(raw=True)
        except (KeyError, ValueError, OSError, TimeoutError) as exc:
            return self.json({"error": str(exc)}, 503)
        plain = kind.replace("a", "0")  # 透明度没用；显卡编码器能直接收这种格式，省掉逐帧转换
        coder = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", plain, "-s", f"{wide}x{high}", "-r", str(FPS), "-i", "-",
             *CODER, "-pix_fmt", plain if NVENC else "yuv420p", "-profile:v", "high", "-level", "4.2",
             "-bf", "0", "-g", str(FPS), "-b:v", f"{kbps}k", "-maxrate", f"{kbps * 5 // 4}k", "-bufsize", f"{kbps}k",
             "-movflags", "empty_moov+default_base_moof+frag_keyframe", "-frag_duration", "250000", "-f", "mp4", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )  # fmt: skip
        with contextlib.suppress(OSError):  # 1080p 每秒约 500 MB，默认 64 KB 的管道跟不上
            fcntl.fcntl(coder.stdin, 1031, 1 << 20)  # F_SETPIPE_SZ
        queue = deque(maxlen=QUEUE)

        def grab():
            """按顺序收下每一帧，消除出帧时刻的抖动。"""
            n = 0
            while coder.poll() is None:
                try:
                    n, _, (w, h, _, pixels) = client.frames.read(n, timeout=0.5, raw=True)
                    if (w, h) == (wide, high):
                        queue.append(pixels)
                except TimeoutError:
                    if frame_age(client) > ALIVE:
                        queue.append(bytes(len(blank)))  # 掉线变黑
                except (OSError, ValueError):
                    time.sleep(0.5)

        def feed():
            image, due = blank, time.monotonic()
            try:
                while True:
                    if queue:
                        image = queue.popleft()
                    coder.stdin.write(image)
                    due = max(due + 1 / FPS, time.monotonic() - 0.25)
                    time.sleep(max(0.0, due - time.monotonic()))
            except (OSError, ValueError):
                pass  # 编码器已结束

        for job in (grab, feed):
            threading.Thread(target=job, daemon=True).start()
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True
        try:
            while data := coder.stdout.read1(65536):
                self.wfile.write(data)
        except OSError:
            pass  # 浏览器已关闭
        finally:
            coder.kill()
            coder.wait()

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
