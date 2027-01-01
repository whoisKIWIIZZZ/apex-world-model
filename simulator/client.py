import argparse
import http.client
import json
import os
import time
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
PORT = int(os.environ.get("R5C_PLAYER_PORT", "37139"))
AUTH = "player.auth" if PORT == 37139 else f"player-{PORT}.auth"
AUTH_FILE = Path(os.environ.get("R5C_PLAYER_DIR", BASE)) / ".work" / AUTH


class Player(AbstractContextManager):
    def __init__(self):
        self.auth = AUTH_FILE.read_text(encoding="ascii").strip()
        self.service = http.client.HTTPConnection(
            "127.0.0.1", PORT, timeout=4
        )

    def __exit__(self, *exc):
        self.service.close()

    def fetch(self, route, data=None):
        body = None if data is None else json.dumps(data).encode()
        self.service.request(
            "GET" if body is None else "POST",
            "/player/" + route,
            body,
            {"Authorization": self.auth, "Content-Type": "application/json"},
        )
        response = self.service.getresponse()
        payload = response.read()
        if response.status != 200:
            raise RuntimeError(
                f"{route} HTTP {response.status}: {payload[:256]!r}"
            )
        return response.headers, payload

    def request(self, route, data=None):
        return json.loads(self.fetch(route, data)[1])

    def state(self):
        return self.request("state")

    def observation(self):
        headers, image = self.fetch("observation.jpg")
        return {
            "frame": int(headers["X-Frame-Id"]),
            "captured_at_ns": int(headers["X-Captured-At-Ns"]),
            "input_id": int(headers["X-Input-Id"]),
            "input_status": headers["X-Input-Status"],
            "size": len(image),
        }, image


def collect(count, interval, frames):
    output = (
        BASE / ".work/captures" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    with Player() as player:
        output.mkdir(parents=True, mode=0o700)
        print(output, flush=True)
        with (output / "samples.jsonl").open("x", encoding="utf-8") as log:
            for i in range(count):
                started = time.monotonic()
                row = {"state": player.state()}
                if frames:
                    meta, jpeg = player.observation()
                    row.update(meta, image=f"{meta['frame']}.jpg")
                    (output / row["image"]).write_bytes(jpeg)
                log.write(json.dumps(row, separators=(",", ":")) + "\n")
                if i + 1 < count:
                    time.sleep(max(0, started + interval - time.monotonic()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="只读采集本地靶场玩家状态和可选的窗口图像"
    )
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument(
        "--interval", type=float, default=0.1, help="最小采样间隔（秒）"
    )
    parser.add_argument(
        "--frames", action="store_true", help="同时保存 384×216 JPEG"
    )
    args = parser.parse_args()
    if args.count < 1 or not 0 <= args.interval < float("inf"):
        parser.error("count 需为正数，interval 需为有限非负数")
    collect(args.count, args.interval, args.frames)
