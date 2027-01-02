"""一条命令管理同一局里的多个客户端（Linux 宿主）。

    export R5C_FLEET=<会话脚本目录>  R5C_FRAMES=<帧目录>  R5C_GLCACHE=<NVIDIA 着色器缓存目录>
    python fleet.py up 4 --gpu 7 --hd 2     开 4 个，其中 2 号按 1080p 渲染，供网页观看
    python fleet.py status                  每个客户端的帧率、CPU、显存
    python fleet.py add 5 / drop 5          加一个 / 退出一个
    python fleet.py guard                   常驻：掉线的客户端自动重新加入
    python fleet.py down                    全部退出

第一个客户端仍由 R5C 自带启动器登录并进靶场，票据、密钥和文件校验都走原流程。
进入靶场后把启动器进程暂停（SIGSTOP）：它的窗口一直重绘，会让自己和 wineserver 白占约一核。
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from clients import Client, program  # noqa: E402

HOME = Path(os.environ.get("R5C_FLEET", "."))
FRAMES = Path(os.environ.get("R5C_FRAMES", "/dev/shm/r5c-multi"))
STATE = FRAMES / "fleet.json"
CACHE = Path(os.environ["R5C_GLCACHE"]) if "R5C_GLCACHE" in os.environ else None  # 沙箱家目录下的 .cache/nvidia/GLCache
SESSIONS = Path(os.environ["R5C_SESSIONS"]) if "R5C_SESSIONS" in os.environ else None  # 附加客户端的会话目录
KEEP = 100 << 30  # 给磁盘留的余量
TICK = os.sysconf("SC_CLK_TCK")
# 工作线程默认跟 CPU 数走，多数在空转；2 个时每帧 CPU 约少三成，帧率反而更高。
THREADS = os.environ.get("R5C_THREADS", "-numworkerthreads 2")
SIZE, HD = (1280, 720), (1920, 1080)  # 游戏不接受低于 720p 的窗口
STALL = 20.0  # 这么久没有新画面算掉线


def load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {"gpu": None, "hd": [], "clients": []}


def save(state: dict) -> None:
    temporary = STATE.with_suffix(".new")
    temporary.write_text(json.dumps(state))
    temporary.replace(STATE)


def script(name: str, *args: str, **env: str) -> str:
    done = subprocess.run(
        ["bash", str(HOME / name), *args], capture_output=True, text=True,
        env={**os.environ, **env}, cwd=HOME,
    )  # fmt: skip
    return done.stdout


def inside(command: str) -> None:
    """在沙箱内执行；命令行经管道送进去。"""
    script("ctl.sh", command)


def role(command: str) -> str | None:
    """由命令行判断进程是谁。"""
    first = command.lower().split(".exe")[0]
    if first.endswith("r5apex_ds"):
        return "服务端"
    if first.endswith("r5apex_dx12.local"):
        tail = first.rsplit("client-", 1)
        return f"{tail[1].split(chr(92))[0]} 号" if len(tail) == 2 else "1 号"
    if "r5claunch" in first:
        return "启动器"
    if first.endswith("wineserver"):
        return "wineserver"
    if " relay " in command or "session_relay" in command:
        return "中转"
    return None


def processes() -> dict[str, dict]:
    """角色 -> CPU 秒、内存 MB、进程号。只看自己的进程。"""
    found: dict[str, dict] = {}
    for entry in filter(str.isdigit, os.listdir("/proc")):
        folder = Path("/proc", entry)
        try:
            if folder.stat().st_uid != os.getuid():
                continue
            who = role(folder.joinpath("cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip())
            if not who:
                continue
            fields = folder.joinpath("stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        row = found.setdefault(who, {"cpu": 0.0, "ram": 0, "pids": []})
        row["cpu"] += (int(fields[11]) + int(fields[12])) / TICK
        row["ram"] += int(fields[21]) * os.sysconf("SC_PAGE_SIZE") >> 20
        row["pids"].append(int(entry))
    return found


def launcher(sig: signal.Signals) -> None:
    for pid in processes().get("启动器", {"pids": []})["pids"]:
        os.kill(pid, sig)


def latest(n: int) -> int:
    try:
        return Client(str(FRAMES), n).frames.latest
    except (OSError, ValueError):
        return -1


def until(test, seconds: float, label: str):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := test():
            return value
        time.sleep(0.5)
    raise TimeoutError("等待超时：" + label)


def log(n: int) -> str:
    try:
        return (HOME / f"logs/join-{n}.log").read_text("utf-8", "replace")
    except OSError:
        return ""


def joined(n: int) -> bool:
    text = log(n)
    if "Error" in text or "error:" in text:
        raise RuntimeError(f"{n} 号加入失败：{text.strip().splitlines()[-1]}")
    return "当前玩家" in text


def join(n: int, hd: bool) -> None:
    """发出启动命令，等它建好窗口就返回；是否进场用 joined() 查。"""
    if n < 2:
        raise ValueError("1 号由启动器打开，不能单独加入")
    (HOME / f"logs/join-{n}.log").unlink(missing_ok=True)
    (FRAMES / f"{program(n)}.shm").unlink(missing_ok=True)
    wide, high = HD if hd else SIZE
    video = f"last_display_width={wide},last_display_height={high},defaultres={wide},defaultresheight={high}"
    if extra := os.environ.get("R5C_VIDEO"):  # 所有附加客户端共用的画质，如 mat_picmip=2
        video += "," + extra
    inside(f"bash /multi/linux/join.sh {n} {wide} {high} {video} {THREADS} >/multi/logs/two-{n}.log 2>&1")
    # 前一个窗口还没稳定就开下一个，合成器会报错并断开那个客户端。
    until(lambda: joined(n) or latest(n) > 30, 90, f"{n} 号出画面")
    time.sleep(3)


def stop(n: int) -> None:
    inside(f'touch "$WINEPREFIX/drive_c/Games/r5c-clients/client-{n}.stop"')
    gone = lambda: f"{n} 号" not in processes()  # noqa: E731
    try:
        until(gone, 20, f"{n} 号退出")
    except TimeoutError:  # 主线程卡死时不会响应退出，端口也一直占着
        for pid in processes().get(f"{n} 号", {"pids": []})["pids"]:
            os.kill(pid, signal.SIGKILL)
        until(gone, 15, f"{n} 号退出")


def cap(fps: int, numbers: list[int]) -> None:
    """改附加客户端的帧率上限。1 号没有命令队列，改不了。"""
    for n in numbers:
        sessions = sorted(SESSIONS.glob(f"*-client{n}")) if SESSIONS else []
        if sessions:
            queue = sessions[-1] / "console.queue"
            count = int(queue.read_text().split()[0]) if queue.exists() else 0
            fresh = queue.with_suffix(".next")
            fresh.write_text(f"{count + 1} fps_max {fps}\n")
            fresh.replace(queue)


def add(numbers: list[int], hd: set[int]) -> None:
    """显卡占满时后来者载入极慢（几分钟都进不来），所以期间给已在场的限帧。"""
    there = [n for n in load()["clients"] if n > 1 and n not in numbers]
    cap(15, there)
    try:
        enter(numbers, hd)
    finally:
        cap(60, there)


def enter(numbers: list[int], hd: set[int]) -> None:
    state = load()
    start = time.monotonic()
    for n in numbers:
        join(n, n in hd)
        state["clients"] = sorted({*state["clients"], n})
        state["hd"] = sorted({*state["hd"]} - {n} | ({n} & hd))
        save(state)
    for n in numbers:
        until(lambda: joined(n), 180, f"{n} 号进场")
        print(f"{n} 号已进场，累计 {time.monotonic() - start:.0f} 秒", flush=True)


def fill_cache(clients: int) -> None:
    """让每个客户端一启动就有编译好的着色器。

    NVIDIA 的磁盘缓存按“同时运行的第几个进程”分文件，每个进程只读自己那份。新客户端分到空文件时
    要从头编译约 8 分钟，停在载入画面、占满 4 个核。所以开局前把最完整的一份复制给其余编号。
    只在会话没运行时调用：运行中的文件正被写入。
    """
    folders = [p for p in CACHE.glob("*/*") if p.is_dir()] if CACHE else []
    tables = [t for d in folders for t in d.glob("*.toc") if t.with_suffix(".bin").exists()]
    if not tables:
        return
    best = max(tables, key=lambda t: t.stat().st_size)
    full, room = best.stat().st_size, best.with_suffix(".bin").stat().st_size
    first = min(int(t.stem, 16) for t in tables if t.stem[:12] == best.stem[:12])
    # 每个客户端前后约有一个别的进程也占一个编号，所以按两倍准备。
    for number in range(first, first + 2 * clients + 6):
        table = best.with_name(f"{number:016x}.toc")
        if table.exists() and table.stat().st_size > 0.84 * full:  # 附加客户端不进菜单，编完约为 1 号的 86%
            continue
        if shutil.disk_usage(best.parent).free < room + KEEP:
            print("磁盘空间不足，其余客户端首次进场要编译着色器", flush=True)
            return
        for source in (best.with_suffix(".bin"), best):
            fresh = table.with_suffix(source.suffix + ".new")
            shutil.copyfile(source, fresh)
            fresh.replace(table.with_suffix(source.suffix))


def up(count: int, gpu: int, hd: set[int]) -> None:
    if "1 号" in processes():
        raise RuntimeError("已有会话在运行，请用 add 或先 down")
    start = time.monotonic()
    fill_cache(count)
    print(f"着色器缓存就绪，{time.monotonic() - start:.0f} 秒", flush=True)
    script("go.sh", GPU=str(gpu))
    until(lambda: "IN-RANGE" in script("until.sh", "1"), 300, "1 号进入靶场")
    print(f"1 号已进场，{time.monotonic() - start:.0f} 秒", flush=True)
    launcher(signal.SIGSTOP)
    Client(str(FRAMES), 1).act()  # 把焦点还给游戏，失去焦点会掉到 17 帧
    save({"gpu": gpu, "hd": [], "clients": [1]})
    add(list(range(2, count + 1)), hd)


def down() -> None:
    launcher(signal.SIGCONT)  # 暂停着的进程不能正常退出
    inside("quit")
    until(lambda: not {"1 号", "服务端"} & processes().keys(), 60, "会话退出")
    STATE.unlink(missing_ok=True)


def status(seconds: float = 4.0) -> None:
    state = load()
    before, frames = processes(), {n: latest(n) for n in state["clients"]}
    time.sleep(seconds)
    after, memory = processes(), {}
    query = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    for line in subprocess.run(query, capture_output=True, text=True).stdout.splitlines():
        pid, used = line.split(", ")
        memory[int(pid)] = int(used) if used.isdigit() else 0
    total = 0.0
    for who, row in sorted(after.items()):
        cpu = (row["cpu"] - before.get(who, row)["cpu"]) / seconds
        total += cpu
        line = f"{who:<10} {cpu:5.2f} 核  内存 {row['ram']:5d} MB"
        if who.endswith("号"):
            n = int(who.split()[0])
            line += f"  显存 {sum(memory.get(p, 0) for p in row['pids']):5d} MB  {(latest(n) - frames.get(n, latest(n))) / seconds:3.0f} 帧"
            line += "  高清" if n in state["hd"] else ""
        print(line)
    print(f"合计 {total:.1f} 核")


def guard() -> None:
    """掉线的附加客户端重新加入；1 号掉线要重开整局，只报告。"""
    seen = {}
    while True:
        state, alive, now = load(), processes(), time.monotonic()
        for n in state["clients"]:
            number = latest(n)
            if n not in seen or number != seen[n][0]:
                seen[n] = number, now
            if f"{n} 号" in alive and now - seen[n][1] < STALL:
                continue
            if n == 1:
                raise RuntimeError("1 号掉线，整局需要重开")
            print(f"{time.strftime('%T')} {n} 号掉线，重新加入", flush=True)
            try:
                if f"{n} 号" in alive:
                    stop(n)
                add([n], set(state["hd"]))
            except (RuntimeError, TimeoutError) as error:
                print(error, flush=True)
            seen.pop(n, None)
        time.sleep(5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("up", "add", "drop", "status", "guard", "down"))
    parser.add_argument("numbers", type=int, nargs="*", help="up：总数；add/drop：编号")
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--hd", type=int, nargs="*", default=[], help="按 1080p 渲染的编号（不能是 1）")
    a = parser.parse_args()
    if a.action in ("up", "add", "drop") and not a.numbers:
        parser.error("需要数量或编号")
    if a.action == "up":
        up(a.numbers[0], a.gpu, set(a.hd))
    elif a.action == "add":
        add(a.numbers, set(a.hd))
    elif a.action == "drop":
        for n in a.numbers:
            state = load()
            state["clients"] = [k for k in state["clients"] if k != n]
            save(state)  # 先改名单，免得 guard 又把它拉回来
            stop(n)
    else:
        {"status": status, "guard": guard, "down": down}[a.action]()


if __name__ == "__main__":
    main()
