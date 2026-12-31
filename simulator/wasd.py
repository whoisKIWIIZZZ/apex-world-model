import asyncio
import json
import os
import secrets
import shlex
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

HOST = os.getenv("R5C_SSH", "range-windows")
RELAY = os.getenv("R5C_RELAY", "/c/Games/R5C-S31/.r5c/runtime/relay")
RANGE = "mp_rr_canyonlands_staging_mu1"


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    keys: list[Literal["W", "A", "S", "D"]] = Field(max_length=4)
    ms: int = Field(ge=50, le=10000)


class Control:
    def __init__(self):
        self.name = "WASD_" + secrets.token_hex(5)
        self.handle = None
        self.serial = 0
        self.lock = asyncio.Lock()
        self.pipe = None

    async def close(self):
        if self.pipe is not None:
            proc, self.pipe = self.pipe, None
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()

    async def query(self, code):
        # 复用专服随附的本地 SDK。凭据和游戏文件都留在 Windows 主机上。
        try:
            async with asyncio.timeout(8):
                if self.pipe is None or self.pipe.returncode is not None:
                    client = (
                        Path(__file__)
                        .with_name("agent.py")
                        .read_text(encoding="utf-8")
                    )
                    command = f"cd {shlex.quote(RELAY)} && ../../python/python.exe -B -u -X utf8 -c {shlex.quote(client)}"
                    self.pipe = await asyncio.create_subprocess_exec(
                        "ssh",
                        "-T",
                        "-oBatchMode=yes",
                        "-oConnectTimeout=4",
                        "-oControlPath=none",
                        HOST,
                        command,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                    )
                self.pipe.stdin.write(
                    (" ".join(code.splitlines()) + "\n").encode()
                )
                await self.pipe.stdin.drain()
                line = await self.pipe.stdout.readline()
                if not line:
                    raise ConnectionError("SSH transport closed")
                result = json.loads(line)
        except asyncio.CancelledError:
            await self.close()
            raise
        except (OSError, json.JSONDecodeError) as error:
            await self.close()
            raise HTTPException(
                503, "无法连接 Windows 上的 R5C 运行环境"
            ) from error
        if "error" in result:
            raise HTTPException(result["status"], result["error"])
        if result["map"] != RANGE:
            raise HTTPException(409, "当前地图不是靶场")
        return result

    async def inspect(self, operation="", *, remove=False):
        # 名称与实体句柄必须同时匹配。换图或槽位被复用后旧请求不能作用于新角色。
        match = (
            f" || p.GetEncodedEHandle() != {self.handle}"
            if self.handle is not None
            else ""
        )
        readback = (
            "rows.append({removed=p.BotCmd_Kick()});"
            if remove
            else """
            rows.append({handle=p.GetEncodedEHandle(),alive=IsAlive(p),origin=p.GetOrigin(),
                         velocity=p.GetVelocity(),angles=p.EyeAngles(),ground=p.IsOnGround(),
                         command=("wasdCommand" in p.s ? p.s.wasdCommand : 0)});
        """
        )
        result = await self.query(
            f"""
            array rows;
            foreach(entity p in GetPlayerArray()) {{
                if(GetMapName() != "{RANGE}" || !p.IsBot() || p.GetPlayerName() != "{self.name}"{match}) continue;
                {operation}
                {readback}
                break;
            }}
            AgentLink_Reply(Agent_Json({{map=GetMapName(),time=Time(),rows=rows}}));
        """
        )
        if not result["rows"]:
            self.handle = None
            return None
        state = result["rows"][0]
        if not remove:
            self.handle = state["handle"]
        return {"name": self.name, "time": result["time"], **state}

    async def spawn(self):
        state = await self.inspect()
        if state:
            return state
        result = await self.query(
            f"""
            int created = GetMapName() == "{RANGE}" ? CreateFakePlayer("{self.name}", -1) : -1;
            AgentLink_Reply(Agent_Json({{map=GetMapName(),edict=created}}));
        """
        )
        if result["edict"] < 0:
            raise HTTPException(409, "靶场拒绝创建 Bot")
        # 角色加入和出生可能分处不同游戏帧。
        async with asyncio.timeout(5):
            while True:
                state = await self.inspect()
                if state and state["alive"]:
                    return state
                await asyncio.sleep(0.05)

    async def move(self, forward, side, ms):
        if not forward and not side:
            return await self.inspect("p.s.wasdCommand <- 0; p.BotCmd_Stop();")
        self.serial += 1
        # 计时和停止都在服务端执行；旧计时器不能取消后来下发的指令。
        return await self.inspect(
            f"""
            if(!IsAlive(p)) continue;
            p.s.wasdCommand <- {self.serial};
            thread void function(entity actor, int seq, float deadline) {{
                while(IsValid(actor) && actor.s.wasdCommand == seq && Time() < deadline - 0.001) {{ WaitFrame(); }}
                if(IsValid(actor) && actor.s.wasdCommand == seq) {{
                    actor.BotCmd_Stop(); actor.s.wasdCommand = 0;
                }}
            }}(p, {self.serial}, Time() + {ms / 1000:.3f});
            p.BotCmd_SetLook(p.EyeAngles());
            p.BotCmd_SetMove({forward:.1f}, {side:.1f}, 0);
        """
        )

    async def remove(self):
        result = await self.inspect(remove=True)
        if result and not result["removed"]:
            raise HTTPException(409, "服务器拒绝释放 Bot")
        self.handle = None
        return {"removed": bool(result)}


bot = Control()


@asynccontextmanager
async def lifespan(app):
    try:
        yield
    finally:
        try:
            if bot.handle is not None:
                await bot.remove()
        finally:
            await bot.close()


app = FastAPI(
    lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
)


@app.middleware("http")
async def local_client(request, call_next):
    if "origin" in request.headers or "sec-fetch-site" in request.headers:
        return Response(status_code=403)
    return await call_next(request)


app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]
)


def require(state):
    if not state:
        raise HTTPException(404, "没有可控制的 Bot，请先 POST /bot")
    return state


@app.post("/bot")
async def spawn():
    async with bot.lock:
        try:
            return await bot.spawn()
        except TimeoutError as error:
            raise HTTPException(504, "等待 Bot 出生超时") from error


@app.get("/state")
async def state():
    async with bot.lock:
        return require(await bot.inspect())


@app.post("/input")
async def move(body: Input):
    keys = set(body.keys)
    forward = ("W" in keys) - ("S" in keys)
    side = ("D" in keys) - ("A" in keys)
    async with bot.lock:
        return require(await bot.move(forward, side, body.ms))


@app.post("/release")
async def release():
    async with bot.lock:
        return require(await bot.move(0, 0, 0))


@app.delete("/bot")
async def remove():
    async with bot.lock:
        return await bot.remove()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--player",
        action="store_true",
        help="连接已在 Windows 靶场中启动的真人接口",
    )
    if parser.parse_args().player:
        os.execvp(
            "ssh",
            [
                "ssh",
                "-NT",
                "-oExitOnForwardFailure=yes",
                "-oControlPath=none",
                "-oServerAliveInterval=15",
                "-oServerAliveCountMax=2",
                "-L",
                "127.0.0.1:37139:127.0.0.1:37139",
                HOST,
            ],
        )
    uvicorn.run(app, host="127.0.0.1", port=37138, access_log=False)
