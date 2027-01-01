import asyncio
import os
import secrets
import time
import tomllib
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from client import AUTH, PORT
from frames import Frames, Shot, Video
from game_input import Action, Controls, Slide
from game_window import Game


async def supervise(game: Game, controls: Controls) -> None:
    next_check = 0.0
    try:
        while not game.disarmed and not game.pressed(0x7B):
            now = time.monotonic()
            if now >= next_check:
                if not game.valid():
                    return
                next_check = now + 0.1
            try:
                controls.tick()
            except HTTPException as exc:
                print("动作中断:", exc.detail, flush=True)
                controls.release("interrupted")
            await asyncio.sleep(0.008 if controls.plan else 0.016)
    finally:
        game.disarmed = True
        print("已停用本次游戏控制和取帧。", flush=True)
        controls.release("disarmed")


async def idle_camera(game: Game, frames: Frames) -> None:
    try:
        while not game.disarmed:
            await asyncio.sleep(0.25)
            await frames.retire()
    finally:
        await frames.retire(shutdown=True)


async def parts(frames: Frames, shot: Shot):
    while True:
        fields = "".join(f"{k}: {v}\r\n" for k, v in shot.headers().items())
        yield (
            f"--frame\r\nContent-Type: image/jpeg\r\n"
            f"Content-Length: {len(shot.data)}\r\n{fields}\r\n"
        ).encode()
        yield shot.data
        yield b"\r\n"
        try:
            shot = await frames.next("jpg")
        except HTTPException:
            yield b"--frame--\r\n"
            return


def create_app() -> FastAPI:
    path = Path(__file__).with_name("controls.toml")
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    game = Game()
    controls = Controls(game, config["bindings"], Slide(**config["slide"]))
    frames = Frames(game, Video(**config["capture"]))
    key = secrets.token_urlsafe(24)
    expected = f"Bearer {key}".encode()

    async def authorize(authorization: str = Header(default="")):
        if not secrets.compare_digest(authorization.encode(), expected):
            raise HTTPException(401, "需要当前游戏会话的 Bearer 令牌")
        if not game.valid():
            raise HTTPException(409, "控制已停用，需在靶场重新启动此窗口")

    @asynccontextmanager
    async def lifespan(app):
        print(f"靶场 PID {game.pid} | F12 紧急停用 | Ctrl+C 退出", flush=True)
        auth = path.parent / ".work" / AUTH
        auth.parent.mkdir(mode=0o700, exist_ok=True)
        auth.write_bytes(expected)
        guard = asyncio.create_task(supervise(game, controls))
        camera = asyncio.create_task(idle_camera(game, frames))
        try:
            yield
        finally:
            game.disarmed = True
            auth.unlink(missing_ok=True)
            guard.cancel()
            try:
                with suppress(asyncio.CancelledError):
                    await guard
            finally:
                await camera

    app = FastAPI(
        lifespan=lifespan,
        dependencies=[Depends(authorize)],
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]
    )

    @app.get("/player/config")
    async def settings():
        return config

    @app.get("/player/state")
    async def state(response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        sample = await asyncio.to_thread(game.state)
        return {
            **sample,
            "input": controls.report(),
            "foreground": bool(game.foreground()),
        }

    @app.post("/player/input")
    async def apply(action: Action):
        return controls.start(action)

    @app.post("/player/slide")
    async def slide():
        return controls.start_slide()

    @app.post("/player/release")
    async def release():
        return controls.release()

    @app.get("/player/frame.png")
    async def png():
        shot = await frames.next("png")
        return Response(
            shot.data, media_type="image/png", headers=shot.headers()
        )

    @app.get("/player/frame.jpg")
    async def jpeg():
        shot = await frames.next("jpg")
        return Response(
            shot.data, media_type="image/jpeg", headers=shot.headers()
        )

    @app.get("/player/observation.jpg")
    async def observation():
        shot = await frames.next("observation")
        headers = shot.headers()
        headers["X-Input-Id"] = str(controls.command)
        headers["X-Input-Status"] = controls.status
        return Response(shot.data, media_type="image/jpeg", headers=headers)

    @app.get("/player/stream.mjpg")
    async def stream():
        first = await frames.next("jpg")
        return StreamingResponse(
            parts(frames, first),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "private, no-store"},
        )

    return app


if __name__ == "__main__":
    config = uvicorn.Config(
        create_app(),
        host="127.0.0.1",
        port=PORT,
        access_log=False,
        timeout_graceful_shutdown=2,
    )
    # 先独占端口，防止第二个进程覆盖已运行会话的令牌。
    with config.bind_socket() as sock:
        uvicorn.Server(config).run(sockets=[sock])
