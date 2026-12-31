import asyncio
import threading
import time
from dataclasses import dataclass
from itertools import count

import cv2
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from windows_capture import (
    CaptureControl,
    Frame,
    InternalCaptureControl,
    WindowsCapture,
)

from game_window import Game


class Video(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    jpeg_width: int = Field(ge=0, le=7680)
    jpeg_quality: int = Field(ge=1, le=100)
    fps: int = Field(ge=1, le=60)


@dataclass(frozen=True)
class Shot:
    data: memoryview
    sequence: int
    timestamp_ns: int
    width: int
    height: int

    def headers(self) -> dict[str, str]:
        return {
            "X-Frame-Id": str(self.sequence),
            "X-Captured-At-Ns": str(self.timestamp_ns),
            "X-Width": str(self.width),
            "X-Height": str(self.height),
            "Cache-Control": "private, no-store",
        }


def encode(frame: Frame, fmt: str, video: Video, seq: int, stamp: int) -> Shot:
    # 映射的 BGRA 内存仅在回调期间可用。PNG 保留完整像素，去掉窗口透明通道。
    image = frame.frame_buffer
    if fmt == "observation":
        # 保留完整视野，直接从 BGRA 缩图，避免先编码 1080p 再解码。
        image = cv2.resize(image, (384, 216), interpolation=cv2.INTER_AREA)
        fmt = "jpg"
        options = [cv2.IMWRITE_JPEG_QUALITY, 86]
    elif fmt == "png":
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        options = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    else:
        if 0 < video.jpeg_width < frame.width:
            height = round(frame.height * video.jpeg_width / frame.width)
            image = cv2.resize(
                image,
                (video.jpeg_width, max(1, height)),
                interpolation=cv2.INTER_AREA,
            )
        options = [cv2.IMWRITE_JPEG_QUALITY, video.jpeg_quality]
    ok, encoded = cv2.imencode("." + fmt, image, options)
    if not ok:
        raise RuntimeError("图像编码失败")
    height, width = image.shape[:2]
    return Shot(memoryview(encoded).cast("B"), seq, stamp, width, height)


class Frames:
    def __init__(self, game: Game, video: Video):
        self.game = game
        self.video = video
        self.numbers = count(1)
        self.lifecycle = asyncio.Lock()
        self.pending_lock = threading.Lock()
        self.pending: dict[str, asyncio.Future[Shot | None]] = {}
        self.hwnd = 0
        self.control: CaptureControl | None = None
        self.last_request = 0.0

    @staticmethod
    def deliver(
        waiter: asyncio.Future[Shot | None], shot: Shot | None
    ) -> None:
        if not waiter.done():
            waiter.set_result(shot)

    def take_requests(self) -> dict[str, asyncio.Future[Shot | None]]:
        with self.pending_lock:
            batch, self.pending = self.pending, {}
            return batch

    def open(self, hwnd: int) -> CaptureControl:
        # 仅绑定游戏 HWND；不对显示器或其它应用执行抓屏。
        capture = WindowsCapture(
            window_hwnd=hwnd,
            cursor_capture=False,
            minimum_update_interval=1000 // self.video.fps,
        )

        @capture.event
        def on_frame_arrived(frame: Frame, control: InternalCaptureControl):
            if self.game.foreground() != hwnd:
                control.stop()
                return
            if not self.pending:
                return
            # 同一帧按格式各编码一次；慢连接不累计旧帧。
            batch = self.take_requests()
            stamp, seq = time.time_ns(), next(self.numbers)
            for fmt, waiter in batch.items():
                try:
                    shot = encode(frame, fmt, self.video, seq, stamp)
                except (cv2.error, RuntimeError, ValueError) as exc:
                    print("取帧失败:", exc, flush=True)
                    shot = None
                waiter.get_loop().call_soon_threadsafe(
                    self.deliver, waiter, shot
                )

        @capture.event
        def on_closed():
            for waiter in self.take_requests().values():
                waiter.get_loop().call_soon_threadsafe(
                    self.deliver, waiter, None
                )

        try:
            return capture.start_free_threaded()
        except Exception as exc:
            # windows-capture 的 Rust 绑定直接抛出 PyException。
            if type(exc) is not Exception:
                raise
            raise RuntimeError(str(exc)) from exc

    async def stop(self) -> None:
        control, self.control = self.control, None
        self.hwnd = 0
        for waiter in self.take_requests().values():
            self.deliver(waiter, None)
        if control is not None and not control.is_finished():
            try:
                await asyncio.to_thread(control.stop)
            except Exception as exc:
                if type(exc) is not Exception:
                    raise
                print("Windows 采集线程退出异常:", exc, flush=True)

    async def retire(self, *, shutdown: bool = False) -> None:
        async with self.lifecycle:
            if self.control is None:
                return
            if (
                shutdown
                or self.game.foreground() != self.hwnd
                or time.monotonic() - self.last_request > 2.0
            ):
                await self.stop()

    async def next(self, fmt: str) -> Shot:
        async with self.lifecycle:
            hwnd = self.game.require()
            if self.control and (
                hwnd != self.hwnd or self.control.is_finished()
            ):
                await self.stop()
            if self.control is None:
                try:
                    self.control = await asyncio.to_thread(self.open, hwnd)
                except (RuntimeError, OSError, ValueError) as exc:
                    raise HTTPException(
                        503, "Windows 无法采集此游戏窗口"
                    ) from exc
                self.hwnd = hwnd
            self.last_request = time.monotonic()
            with self.pending_lock:
                waiter = self.pending.get(fmt)
                if waiter is None:
                    waiter = asyncio.get_running_loop().create_future()
                    self.pending[fmt] = waiter
        try:
            shot = await asyncio.wait_for(asyncio.shield(waiter), 2.0)
        except TimeoutError as exc:
            with self.pending_lock:
                if self.pending.get(fmt) is waiter:
                    del self.pending[fmt]
            raise HTTPException(504, "游戏窗口未在限时内产生新帧") from exc
        self.game.require(hwnd)
        if shot is None:
            raise HTTPException(503, "游戏窗口关闭或图像编码失败")
        return shot
