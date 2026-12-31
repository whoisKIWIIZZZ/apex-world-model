import asyncio
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import aiohttp
from aiohttp import web

from client import AUTH_FILE

BASE = Path(__file__).resolve().parent
HOSTS = {"127.0.0.1:37140", "localhost:37140"}
SOURCE = "http://127.0.0.1:37139/player"


@web.middleware
async def local_only(request, handler):
    if request.host not in HOSTS:
        raise web.HTTPForbidden()
    if (
        request.headers.get("Sec-Fetch-Site") == "cross-site"
        and request.path != "/"
    ):
        raise web.HTTPForbidden()
    response = await handler(request)
    if not response.prepared:
        response.headers.update(
            {
                "Cache-Control": "private, no-store",
                "X-Frame-Options": "DENY",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Referrer-Policy": "no-referrer",
            }
        )
    return response


class Viewer:
    def __init__(self):
        self.page = (BASE / "viewer.html").read_bytes()
        self.listeners: set[asyncio.Queue] = set()
        self.pump: asyncio.Task | None = None
        self.client: aiohttp.ClientSession

    async def lifespan(self, app):
        # 令牌仅保存在本机服务进程中，浏览器只能获取画面。
        auth = AUTH_FILE.read_text(encoding="ascii").strip()
        async with aiohttp.ClientSession(
            headers={"Authorization": auth},
            timeout=aiohttp.ClientTimeout(
                total=None, sock_connect=3, sock_read=5
            ),
        ) as self.client:
            yield
            await self.stop()

    async def stop(self):
        task, self.pump = self.pump, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    def publish(self, message):
        # 只保留每个观看者尚未消费的最新一帧。
        for queue in self.listeners:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(message)

    async def relay(self):
        while self.listeners:
            try:
                async with self.client.get(
                    SOURCE + "/stream.mjpg", allow_redirects=False
                ) as source:
                    if source.status == 200:
                        reader = aiohttp.MultipartReader.from_response(source)
                        async for part in reader:
                            frame = await part.read(decode=False)
                            if frame:
                                self.publish(frame)
                    elif source.status == 409:
                        self.publish(
                            "请将靶场切回前台，或检查本次会话是否已结束"
                        )
                    elif source.status == 401:
                        self.publish("游戏会话已更换，请重新连接")
                    else:
                        self.publish("暂时没有新画面，正在重连")
            except (aiohttp.ClientError, TimeoutError, ValueError):
                self.publish("等待游戏画面，正在重连")
            await asyncio.sleep(0.8)

    async def index(self, request):
        return web.Response(
            body=self.page, content_type="text/html", charset="utf-8"
        )

    async def live(self, request):
        if request.headers.get("Origin") != "http://" + request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(
            compress=False, heartbeat=10, max_msg_size=32
        )
        await ws.prepare(request)
        queue = asyncio.Queue(maxsize=1)
        self.listeners.add(queue)
        if self.pump is None:
            self.pump = asyncio.create_task(self.relay())
        try:
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT or msg.data != "next":
                    break
                try:
                    value = await asyncio.wait_for(queue.get(), 6)
                except TimeoutError:
                    value = "等待游戏窗口更新"
                if isinstance(value, str):
                    await ws.send_str(value)
                else:
                    await ws.send_bytes(value)
        finally:
            self.listeners.discard(queue)
            if not self.listeners:
                await self.stop()
        return ws

    async def snapshot(self, request):
        try:
            async with self.client.get(
                SOURCE + "/frame.png", allow_redirects=False
            ) as source:
                if source.status != 200:
                    raise web.HTTPServiceUnavailable(text="游戏窗口当前不可用")
                name = datetime.now().strftime("r5c-%Y%m%d-%H%M%S.png")
                return web.Response(
                    body=await source.read(),
                    content_type="image/png",
                    headers={
                        "Content-Disposition": f'attachment; filename="{name}"'
                    },
                )
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise web.HTTPServiceUnavailable(text="无法读取游戏画面") from exc


if __name__ == "__main__":
    viewer = Viewer()
    app = web.Application(middlewares=[local_only])
    app.cleanup_ctx.append(viewer.lifespan)
    app.add_routes(
        [
            web.get("/", viewer.index),
            web.get("/live", viewer.live),
            web.get("/frame.png", viewer.snapshot),
        ]
    )
    web.run_app(app, host="127.0.0.1", port=37140, access_log=None)
