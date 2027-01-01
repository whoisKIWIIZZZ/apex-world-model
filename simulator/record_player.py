"""录制 Windows 上真人玩家的游戏画面，只存本机。

只抓指定游戏进程的窗口，不抓桌面，也不记录键盘；操作可以由服务端记录的位置和视角推出。
每段 10 分钟：<时间>.mp4 和 <时间>.jsonl（每帧的时刻，以及每秒一次“本机时间 ↔ 服务端时间”）。
创建 <目录>/stop 文件即停止。须在登录用户的桌面会话内运行。
"""

import argparse
import json
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
from windows_capture import WindowsCapture

from duel import client_box, window_of

SIZE, FPS, PART = (768, 432), 60, 600  # 与策略输入同尺寸
MIN_FREE = 20 * 2**30  # 磁盘剩余不足 20 GB 就停


def first_client(game):
    import psutil

    for session in sorted((game / ".r5c/logs").glob("20??????-??????-*"), reverse=True):
        try:
            info = json.loads((session / "client-native.json").read_text("utf-8-sig"))
            process = psutil.Process(int(info["pid"]))
            if abs(process.create_time() - info["create_time"]) < 0.001:
                return process.pid
        except (OSError, ValueError, KeyError, psutil.Error):
            continue
    raise SystemExit("游戏没有在运行")


class Part:
    def __init__(self, folder):
        name = folder / time.strftime("%Y%m%d-%H%M%S")
        self.video = None
        for api, code in ((cv2.CAP_MSMF, "H264"), (cv2.CAP_ANY, "mp4v")):
            video = cv2.VideoWriter(f"{name}.mp4", api, cv2.VideoWriter_fourcc(*code), FPS, SIZE)
            if video.isOpened():
                self.video, self.code = video, code
                break
        if self.video is None:
            raise RuntimeError("没有可用的视频编码器")
        self.notes = open(f"{name}.jsonl", "w", encoding="utf-8")
        self.count, self.began = 0, time.time()
        print("录制", f"{name}.mp4", self.code, flush=True)

    def note(self, **row):
        self.notes.write(json.dumps(row) + "\n")

    def close(self):
        self.video.release()
        self.notes.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stop = a.out / "stop"
    stop.unlink(missing_ok=True)
    sys.path[:0] = [str(a.game / ".r5c/runtime/relay"), str(a.game / ".r5c/runtime")]
    from local_server_query import query

    import ctypes

    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    hwnd = window_of(first_client(a.game))
    x, y, w, h = client_box(hwnd)
    frames, closed = queue.Queue(maxsize=30), threading.Event()
    lost = [0]
    capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, minimum_update_interval=16)

    @capture.event
    def on_frame_arrived(frame, control):
        image = cv2.resize(frame.frame_buffer[y : y + h, x : x + w, :3], SIZE, interpolation=cv2.INTER_AREA)
        try:
            frames.put_nowait((time.time(), image))
        except queue.Full:
            lost[0] += 1  # 宁可丢帧也不拖慢游戏

    @capture.event
    def on_closed():
        closed.set()

    control = capture.start_free_threaded()
    clock = queue.Queue()

    def sync():
        while not closed.is_set() and not stop.exists():
            try:
                before = time.time()
                server = float(json.loads(query("AgentLink_Reply(Agent_Json({t=Time()}));")["reply"])["t"])
                clock.put((before, time.time(), server))
            except Exception:
                pass
            time.sleep(1)

    threading.Thread(target=sync, daemon=True).start()
    part, seen, report = None, 0, time.time()
    try:
        while not closed.is_set() and not stop.exists():
            try:
                stamp, image = frames.get(timeout=1)
            except queue.Empty:
                continue
            if part is None or time.time() - part.began > PART:
                if part:
                    part.close()
                if shutil.disk_usage(a.out).free < MIN_FREE:
                    print("磁盘空间不足，停止", flush=True)
                    part = None
                    break
                part = Part(a.out)
            part.video.write(image)
            part.note(frame=part.count, t=stamp)
            part.count += 1
            seen += 1
            while not clock.empty():
                before, after, server = clock.get()
                part.note(before=before, after=after, server=server)
            if time.time() - report > 10:
                print(f"{seen / (time.time() - report):.0f} 帧/秒，丢 {lost[0]}", flush=True)
                seen, report = 0, time.time()
    finally:
        if part:
            part.close()
        control.stop()
        print("已停止", flush=True)


if __name__ == "__main__":
    main()
