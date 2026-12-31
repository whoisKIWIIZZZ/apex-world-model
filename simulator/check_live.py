import math
import time

import httpx


def request(method, path, **kwargs):
    response = api.request(method, path, **kwargs)
    if not response.is_success:
        raise RuntimeError(f"{path}: {response.status_code} {response.text}")
    return response.json()


def press(keys, ms):
    return request("POST", "/input", json={"keys": list(keys), "ms": ms})


def settled():
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        state = request("GET", "/state")
        if (
            not state["command"]
            and math.hypot(*state["velocity"][:2]) < 1
            and state["ground"]
        ):
            return state
        time.sleep(0.04)
    raise AssertionError(f"角色未停止：{state}")


def measure(keys, expected):
    before = press(keys, 350)
    after = settled()
    assert (
        before["command"]
        and after["handle"] == before["handle"]
        and after["alive"]
    )
    dx, dy, _ = [b - a for a, b in zip(before["origin"], after["origin"])]
    yaw = math.radians(before["angles"][1])
    forward = dx * math.cos(yaw) + dy * math.sin(yaw)
    side = dx * math.sin(yaw) - dy * math.cos(yaw)
    print(
        keys,
        "坐标",
        before["origin"],
        "→",
        after["origin"],
        "前/右",
        round(forward, 2),
        round(side, 2),
        flush=True,
    )
    for axis, direction in zip((forward, side), expected):
        assert axis * direction > 3 if direction else abs(axis) < 3, (
            keys,
            axis,
            direction,
        )


with httpx.Client(
    base_url="http://127.0.0.1:37138", trust_env=False, timeout=12
) as api:
    for bad in (
        {"keys": ["Q"], "ms": 100},
        {"keys": ["W"], "ms": 0},
        {"keys": ["W"], "ms": 10001},
    ):
        assert api.post("/input", json=bad).status_code == 422
    assert (
        api.get("/state").status_code == 404
    ), "已有 Bot 占用此 API，停止测试"
    try:
        created = request("POST", "/bot")
        print("出生", created, flush=True)
        assert request("POST", "/bot")["handle"] == created["handle"]
        settled()
        for key, axes in [
            ("W", (1, 0)),
            ("S", (-1, 0)),
            ("A", (0, -1)),
            ("D", (0, 1)),
            ("WD", (1, 1)),
            ("SA", (-1, -1)),
        ]:
            measure(key, axes)
        for pair in ("WS", "AD", ""):
            before = press(pair, 200)
            assert before["command"] == 0
            assert math.dist(settled()["origin"], before["origin"]) < 1
        first = press("W", 300)
        second = press("D", 2000)
        time.sleep(0.35)
        current = request("GET", "/state")
        assert current["time"] - first["time"] > 0.3
        assert current["command"] == second["command"] != first["command"]
        assert request("POST", "/release")["command"] == 0
        assert settled()["time"] < second["time"] + 2
        print("相反按键、指令替换、提前停止、入参限制通过")
    finally:
        print("释放", request("DELETE", "/bot"))
    assert api.get("/state").status_code == 404
