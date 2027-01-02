"""让第二个（或更多）客户端加入已经由启动器打开的 R5C 靶场。

第一个客户端照常由启动器登录并进入靶场；本程序只连接那个已在运行的服务端，
不处理登录票据，也不修改 R5C 安装目录里的任何文件。

    .r5c/python/python.exe -B -X utf8 second_client.py join --game <游戏目录>

每个附加客户端拥有：
  * 独立的程序目录（小文件复制、资源目录用联接），第一个中转进程因此不会认错进程；
  * 独立的中转进程、UDP 端口、UID、名字和存档目录。
探针 DLL 把端口写死为 37131。附加客户端连接之前，只在它自己的进程内存里改端口。
"""

import argparse
import contextlib
import json
import os
import re
import runpy
import shutil
import socket
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

BASE_PORT = 37131
BASE_UID = 9900000031
RESOURCES = {
    "audio", "bin", "cfg", "LiveAPI", "maps", "materials",
    "media", "mods", "paks", "platform", "r2", "vpk",
}  # fmt: skip
SKIP = ("EAAntiCheat", "R5CLauncher", "r5apex_dx12.exe", "GameInfo_Retail.txt")
# 引擎默认把失去焦点的窗口限制在 10 fps。
OPTIONS = (
    "-windowed -w 1280 -h 720 +fps_max 60 +not_focus_sleep 0"
)
# mov ecx, 37131 / cmp ax, cx：DLL 的四处端口检查。
PORT_CHECK = re.compile(rb"\xb9(..\x00\x00)\x66\x3b\xc1", re.S)
PORT_SITES = 4
PORT_TEXTS = (b"connect 127.0.0.1:%d\n\0", b"127.0.0.1:%d\0")


class Slot:
    """第 index 个附加客户端的全部路径和编号。index 从 2 开始。"""

    def __init__(self, game: str, work: str, index: int):
        if not 2 <= index <= 60:
            raise ValueError("index 取 2–60")
        self.game = Path(game).resolve()
        self.work = Path(work).resolve()
        self.index = index
        self.runtime = self.game / ".r5c/runtime"
        self.tree = self.work / f"client-{index}"
        self.state = self.work / f"state-{index}"
        self.logs = self.work / "logs"
        self.stop = self.work / f"client-{index}.stop"
        self.port = BASE_PORT + 10 * (index - 1)
        self.uid = BASE_UID + index - 1

    def arguments(self) -> list[str]:
        return [
            "--game", str(self.game), "--work", str(self.work),
            "--index", str(self.index),
        ]  # fmt: skip

    def configure(self):
        """导入 R5C 模块，并把当前进程看到的客户端路径换成本客户端的。"""
        sys.path[:0] = [str(self.runtime / "relay"), str(self.runtime)]
        import layout
        from relay import layout as packaged

        if REMOTE:
            redirect_scripts()

        for module in (layout, packaged):
            module.CLIENT_EXE = self.tree / "r5apex_dx12.local.exe"
            module.GAMEINFO = self.tree / "GameInfo_Retail.txt"
            module.OODLE_STATE_DIR = self.state / "oodle-fixtures"
            module.CHAR_MAP_STATE_DIR = self.state / "character-map"
            module.CHAR_MAP_LIVE = (
                module.CHAR_MAP_STATE_DIR / "c2s_rpc_character_map131.json"
            )
            module.LOGS = self.logs
        return layout


def build_tree(slot: Slot) -> None:
    """复制根目录小文件，联接大资源目录。已有目录会更新变化的文件。"""
    import _winapi

    slot.tree.mkdir(parents=True, exist_ok=True)
    for source in slot.game.iterdir():
        target = slot.tree / source.name
        if source.is_dir():
            if source.name in RESOURCES and not target.exists():
                _winapi.CreateJunction(str(source), str(target))
            if source.name in RESOURCES and any(source.iterdir()):
                # Wine 11 能创建联接但读不到内容，需在 Linux 侧建符号链接。
                if not any(target.iterdir()):
                    target.rmdir()
                    raise RuntimeError(
                        "目录联接不可用；Linux 上请先运行 linux/link_client.sh"
                    )
        elif not source.name.startswith(SKIP):
            old = target.stat() if target.exists() else None
            new = source.stat()
            if old is None or (old.st_size, old.st_mtime) != (
                new.st_size,
                new.st_mtime,
            ):
                shutil.copy2(source, target)


def patch_image(image: bytes, old: int, new: int) -> list[tuple[int, bytes]]:
    """返回 (偏移, 新字节)。数量与已知版本不符时拒绝修改。"""
    edits = [
        (m.start(1), struct.pack("<I", new))
        for m in PORT_CHECK.finditer(image)
        if m[1] == struct.pack("<I", old)
    ]
    if len(edits) != PORT_SITES:
        raise RuntimeError(f"探针版本不符：找到 {len(edits)} 处端口检查")
    for text in PORT_TEXTS:
        before, after = text % old, text % new
        if len(before) != len(after):
            raise ValueError("端口必须是五位数")
        found = [m.start() for m in re.finditer(re.escape(before), image)]
        # 第二个模式不能误中第一个字符串，其后接换行而非结束符。
        if len(found) != 1:
            raise RuntimeError(f"探针版本不符：{before!r} 出现 {len(found)} 次")
        edits.append((found[0], after))
    return edits


# 探针自带一条控制台命令队列：只认固定的动作名，且一次会话最多 1024 条。
# 在附加客户端里放宽为任意命令，这样不占用前台窗口就能同时控制多个客户端。
QUEUE_EDITS = (
    # 动作名白名单函数：直接返回真。
    (0x38270, bytes.fromhex("4c8bdc49895b"), bytes.fromhex("b001c3")),
    # 序号上限。
    (0x41CA0, bytes.fromhex("3dff030000"), bytes.fromhex("3dffffff7f")),
    # 解析格式：命令可以含空格，直到行尾。
    (0x5EC5D0, b"%u %63s %c\0", b"%u %63[^\n]\0"),
)
QUEUE_PATH = 0x17DBBE0  # 队列文件路径，0x800 字节
COMMAND_LIMIT = 63


def queue_edits(image: bytes, path: str) -> list[tuple[int, bytes]]:
    for offset, before, _ in QUEUE_EDITS:
        if image[offset : offset + len(before)] != before:
            raise RuntimeError(f"探针版本不符：{offset:#x} 处内容不同")
    data = path.encode("mbcs" if os.name == "nt" else "utf-8") + b"\0"
    if len(data) > 0x800:
        raise ValueError("队列路径过长")
    # 路径最后写入：它非空时探针才开始读取队列。
    return [(at, new) for at, _, new in QUEUE_EDITS] + [(QUEUE_PATH, data)]


class Console:
    """向一个附加客户端发送控制台命令；探针每 20 毫秒读取一次最新的一行。"""

    def __init__(self, path):
        self.path = Path(path)
        self.sequence = 0
        with contextlib.suppress(OSError, ValueError, IndexError):
            self.sequence = int(self.path.read_text("ascii").split()[0])

    def send(self, *commands: str) -> int:
        line = ";".join(commands)
        if not 0 < len(line) <= COMMAND_LIMIT or "\n" in line:
            raise ValueError(f"命令须为 1–{COMMAND_LIMIT} 个字符：{line!r}")
        self.sequence += 1
        temporary = self.path.with_suffix(".next")
        temporary.write_bytes(f"{self.sequence} {line}\n".encode("ascii"))
        for attempt in range(50):
            try:
                temporary.replace(self.path)
                return self.sequence
            except PermissionError:  # 探针正在读取
                time.sleep(0.001)
        raise RuntimeError("命令队列文件被占用")


def patch_process(pid: int, port: int, queue: str) -> None:
    import ctypes as c
    from ctypes import wintypes as w

    k = c.WinDLL("kernel32", use_last_error=True)
    ps = c.WinDLL("psapi", use_last_error=True)
    size = c.c_size_t
    k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    k.OpenProcess.restype = w.HANDLE
    k.CloseHandle.argtypes = [w.HANDLE]
    for name in ("ReadProcessMemory", "WriteProcessMemory"):
        getattr(k, name).argtypes = [
            w.HANDLE, c.c_void_p, c.c_void_p, size, c.POINTER(size),
        ]  # fmt: skip
    k.VirtualProtectEx.argtypes = [
        w.HANDLE, c.c_void_p, size, w.DWORD, c.POINTER(w.DWORD),
    ]  # fmt: skip
    k.FlushInstructionCache.argtypes = [w.HANDLE, c.c_void_p, size]
    ps.EnumProcessModules.argtypes = [
        w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD),
    ]  # fmt: skip
    ps.GetModuleBaseNameW.argtypes = [
        w.HANDLE, c.c_void_p, w.LPWSTR, w.DWORD,
    ]  # fmt: skip

    def check(ok):
        if not ok:
            raise c.WinError(c.get_last_error())

    handle = k.OpenProcess(0x0438, False, pid)  # 查询、读、写、改保护
    check(handle)
    try:
        modules = (c.c_void_p * 1024)()
        need = w.DWORD()
        check(
            ps.EnumProcessModules(
                handle, modules, c.sizeof(modules), c.byref(need)
            )
        )
        name = c.create_unicode_buffer(260)
        for base in modules[: need.value // c.sizeof(c.c_void_p)]:
            ps.GetModuleBaseNameW(handle, base, name, 260)
            if name.value.lower() == "s31_bootstrap_probe.dll":
                break
        else:
            raise RuntimeError("客户端没有加载探针 DLL")

        def read(address, count):
            data, got = c.create_string_buffer(count), size()
            check(
                k.ReadProcessMemory(handle, address, data, count, c.byref(got))
            )
            return data.raw

        header = read(base, 4096)
        pe = struct.unpack_from("<I", header, 0x3C)[0]
        sections = struct.unpack_from("<H", header, pe + 6)[0]
        table = pe + 24 + struct.unpack_from("<H", header, pe + 20)[0]
        image = bytearray(struct.unpack_from("<I", header, pe + 80)[0])
        for n in range(sections):
            row = table + 40 * n
            if header[row : row + 8].rstrip(b"\0") in (b".text", b".rdata"):
                length, rva = struct.unpack_from("<II", header, row + 8)
                image[rva : rva + length] = read(base + rva, length)
        original = bytes(image)
        edits = patch_image(original, BASE_PORT, port)
        for offset, data in edits + queue_edits(original, queue):
            address, old, got = base + offset, w.DWORD(), size()
            check(
                k.VirtualProtectEx(
                    handle, address, len(data), 0x40, c.byref(old)
                )
            )
            check(
                k.WriteProcessMemory(
                    handle, address, data, len(data), c.byref(got)
                )
            )
            check(
                k.VirtualProtectEx(
                    handle, address, len(data), old.value, c.byref(old)
                )
            )
            k.FlushInstructionCache(handle, address, len(data))
            if read(address, len(data)) != data:
                raise RuntimeError("端口修改未生效")
    finally:
        k.CloseHandle(handle)


# 加入另一台机器上的服务端：R5C_REMOTE=<游戏端口>,<脚本端口>，由 linux/remote.py 转发。
REMOTE = [int(v) for v in os.environ.get("R5C_REMOTE", "").split(",") if v]


def redirect_scripts() -> None:
    """R5C 的脚本查询固定连 37019；加入远程服务端时换成转发端口。"""
    original = socket.create_connection

    def connect(address, *args, **kwargs):
        if address == ("127.0.0.1", 37019):
            address = ("127.0.0.1", REMOTE[1])
        return original(address, *args, **kwargs)

    socket.create_connection = connect


class PortSocket(socket.socket):
    """把中转程序写死的本地端口换成本客户端的端口。"""

    port = BASE_PORT

    def bind(self, address):
        if address == ("127.0.0.1", BASE_PORT):
            address = ("127.0.0.1", self.port)
        super().bind(address)

    def connect(self, address):
        if REMOTE and address == ("127.0.0.1", 37132):
            address = ("127.0.0.1", REMOTE[0])
        super().connect(address)


class SocketModule:
    socket = PortSocket

    def __getattr__(self, name):
        return getattr(socket, name)


def own_player(code: str, name: str) -> str:
    """装备同步脚本默认只有一名玩家；改为只看本客户端的玩家。"""
    if "GetPlayerArray()" not in code:
        return code
    return (
        "array<entity> r5cOwn; foreach(entity r5cP in GetPlayerArray()) "
        f'if(r5cP.GetPlayerName()=="{name}") r5cOwn.append(r5cP); '
        + code.replace("GetPlayerArray()", "r5cOwn")
    )


def adapt(slot: Slot, name: str) -> None:
    """只改当前中转进程：端口、UID、玩家选择，以及它启动的辅助脚本。"""
    import handshake

    handshake.OFFLINE_UID = slot.uid
    import relay_equipment164 as equipment
    import session_relay

    PortSocket.port = slot.port
    session_relay.socket = SocketModule()
    original = equipment.unwrap
    equipment.unwrap = lambda code: original(own_player(code, name))
    run = subprocess.run
    relay = (slot.runtime / "relay").resolve()

    def redirected(command, *args, **kwargs):
        if isinstance(command, list) and command[0] == sys.executable:
            for n, item in enumerate(command):
                if (
                    item.endswith(".py")
                    and Path(item).resolve().parent == relay
                ):
                    command = [
                        sys.executable, "-B", "-X", "utf8", __file__,
                        "script", *slot.arguments(), *command[n:],
                    ]  # fmt: skip
                    break
        return run(command, *args, **kwargs)

    subprocess.run = redirected


def run_relay(slot: Slot, name: str, rest: list[str]) -> None:
    slot.configure()
    adapt(slot, name)
    import session_relay

    sys.argv = ["session_relay.py", *rest]
    session_relay.main()


def run_script(slot: Slot, rest: list[str]) -> None:
    slot.configure()
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")


def first_session(slot: Slot, early: bool = False) -> tuple[Path, dict]:
    """找到启动器正在运行且已进入靶场的会话；early 时不要求已经进入。"""
    import psutil

    for session in sorted(
        (slot.game / ".r5c/logs").glob("20??????-??????-*"), reverse=True
    ):
        try:
            native = json.loads(
                (session / "client-native.json").read_text("utf-8-sig")
            )
            state = (session / "native-route-state.txt").read_text().split()
            started = psutil.Process(int(native["pid"])).create_time()
        except (OSError, ValueError, KeyError, psutil.Error):
            continue
        if abs(started - native["create_time"]) < 0.001:
            if state[0] != str(native["pid"]) or (state[3] != "1" and not early):
                raise RuntimeError("第一个客户端还没有进入靶场")
            if state[2] not in ("firingrange", "play"):
                raise RuntimeError("第一个客户端需要在靶场或自定义模式中")
            route = json.loads(
                (session / "route-environment.json").read_text("utf-8-sig")
            )
            return session, {**route, "name": state[2]}
    raise RuntimeError("请先用启动器登录并进入靶场")


def humans() -> list[dict]:
    from local_server_query import query

    code = (
        "array rows; foreach(entity p in GetPlayerArray()) if(!p.IsBot()) "
        "rows.append({name=p.GetPlayerName(),handle=p.GetEncodedEHandle(),"
        "alive=IsAlive(p)}); AgentLink_Reply(Agent_Json({rows=rows}));"
    )
    return json.loads(query(code)["reply"])["rows"]


def join_squad(name: str, leader: str) -> dict:
    """靶场给每支队伍一个独立的 realm，不同 realm 的玩家互相看不见。

    把 name 放进 leader 的队伍和 realm；只改 name，不动 leader。
    """
    from local_server_query import query

    code = (
        "entity a=null; entity b=null; foreach(entity p in GetPlayerArray()) "
        f'{{ if(p.GetPlayerName()=="{leader}") a=p; '
        f'if(p.GetPlayerName()=="{name}") b=p; }} '
        "if(b.GetTeam()!=a.GetTeam()) SetTeam(b,a.GetTeam()); "
        "b.RemoveFromAllRealms(); b.AddToOtherEntitysRealms(a); "
        "foreach(entity w in b.GetMainWeapons()) { w.RemoveFromAllRealms(); "
        "w.AddToOtherEntitysRealms(a); } "
        "AgentLink_Reply(Agent_Json({shared=b.DoesShareRealms(a),"
        "team=b.GetTeam(),leader_team=a.GetTeam()}));"
    )
    result = json.loads(query(code)["reply"])
    if not result["shared"] or result["team"] != result["leader_team"]:
        raise RuntimeError(f"未能与 {leader} 进入同一分层：{result}")
    return result


def wait(test, seconds: float, label: str):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := test():
            return value
        time.sleep(0.1)
    raise TimeoutError("等待超时：" + label)


def desktop_session(pid: int) -> int:
    import ctypes as c

    number = c.c_ulong()
    if not c.WinDLL("kernel32").ProcessIdToSessionId(pid, c.byref(number)):
        raise RuntimeError("无法读取进程所在的桌面会话")
    return number.value


def relaunch_on_desktop(slot: Slot, name: str, options: str, early: bool, video: str = "") -> None:
    """SSH 终端没有显示器，游戏在其中会崩溃；经计划任务转到登录用户的桌面。"""
    slot.logs.mkdir(parents=True, exist_ok=True)
    slot.stop.unlink(missing_ok=True)
    task = f"r5c-client-{slot.index}"
    output = slot.logs / f"{task}.txt"
    output.write_bytes(b"")
    command = subprocess.list2cmdline(
        [
            sys.executable, "-B", "-u", "-X", "utf8", os.path.abspath(__file__),
            "join", *slot.arguments(), "--name", name, f"--options={options}", f"--video={video}", *(["--early"] if early else []),
        ]
    )  # fmt: skip
    script = slot.work / f"{task}.cmd"
    script.write_text(
        f'@chcp 65001 >nul\r\n@{command} > "{output}" 2>&1\r\n'
        f'@echo [exit] >> "{output}"\r\n',
        encoding="utf-8",
        newline="",
    )
    subprocess.run(
        [
            "schtasks", "/create", "/f", "/it", "/sc", "once", "/st", "00:00",
            "/tn", task, "/tr", f'"{script}"',
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    print("当前终端没有桌面，已转到登录用户的桌面启动", flush=True)
    try:
        subprocess.run(
            ["schtasks", "/run", "/tn", task], check=True, capture_output=True
        )
        with output.open(encoding="utf-8", errors="replace") as log:
            while True:
                try:
                    line = log.readline()
                    if line.startswith("[exit]"):
                        return
                    if line:
                        print(line, end="", flush=True)
                    else:
                        time.sleep(0.2)
                except KeyboardInterrupt:
                    slot.stop.touch()
    finally:
        subprocess.run(
            ["schtasks", "/delete", "/f", "/tn", task], capture_output=True
        )


def inherit_profile(layout, source: Path, target: Path, uid: int) -> list[str]:
    """让附加客户端沿用主客户端的设置、装备、靶场设置和外观。

    画面、键鼠设置和装备由客户端从自己的用户目录读取；靶场设置和外观由服务端
    按 UID 存在主客户端的存档里，所以要在那里为附加 UID 也放一份。
    只写附加 UID 自己的文件。存档用当前 Windows 账户加密，可以直接复制。
    """
    if uid == BASE_UID:
        raise ValueError("不能覆盖第一个客户端的存档")
    pairs = [
        (source / name, target / name)
        for name in (
            "local/settings.cfg",
            "local/videoconfig.txt",
            "profile/profile.cfg",
        )
    ]
    saves = [
        p
        for p in (source / layout.SAVE_DIRNAME / "accounts").glob("*")
        if (p / layout.EQUIPMENT_FILENAME).is_file()
    ]
    if saves:
        # 最近写过装备的账户就是正在使用的账户。
        main = max(
            saves, key=lambda p: (p / layout.EQUIPMENT_FILENAME).stat().st_mtime
        )
        pairs.append(
            (
                main / layout.EQUIPMENT_FILENAME,
                layout.saves_path(target, uid) / layout.EQUIPMENT_FILENAME,
            )
        )
        prefs = main / layout.PREFS_DIRNAME
        pairs += [
            (old, prefs / str(uid) / old.name)
            for old in (prefs / str(BASE_UID)).glob("*.dat")
        ]
    copied = []
    for old, new in pairs:
        if old.is_file():
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old, new)
            copied.append(new.name)
    return copied


def adjust_video(path: Path, changes: str) -> None:
    """改附加客户端自己的画质配置；changes 形如 mat_picmip=4,stream_memory=300000。"""
    text = path.read_text("utf-8")
    for item in filter(None, changes.split(",")):
        name, _, value = item.partition("=")
        if not re.fullmatch(r"\w+", name) or not re.fullmatch(r"[\d.]+", value):
            raise ValueError(f"画质设置格式不对：{item!r}")
        line = f'"setting.{name}"\t\t"{value}"'
        text, n = re.subn(rf'"setting\.{name}"\s+"[^"]*"', line, text)
        if not n:
            end = text.rindex("}")
            text = f"{text[:end]}\t{line}\n{text[end:]}"
    path.write_text(text, "utf-8", newline="")


def server_ready() -> bool:
    """服务端已载入地图、能执行脚本。"""
    with contextlib.suppress(Exception):
        humans()
        return True
    return False


def join(slot: Slot, name: str, options: list[str], early: bool = False, video: str = "") -> None:
    """early：大逃杀用。与第一个客户端同时启动，服务端一就绪就连接，赶在人机占满名额之前。"""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name):
        raise ValueError("名字只能用字母、数字、下划线和连字符")
    first, source = first_session(slot, early)
    native = json.loads((first / "client-native.json").read_text("utf-8-sig"))
    if desktop_session(os.getpid()) != desktop_session(int(native["pid"])):
        return relaunch_on_desktop(slot, name, " ".join(options), early, video)
    slot.stop.unlink(missing_ok=True)
    layout = slot.configure()
    import psutil

    present = [] if early else [p["name"] for p in humans()]
    if name in present:
        raise RuntimeError("服务端已有同名玩家")
    if not present and not early:
        raise RuntimeError("服务端没有玩家，无法确定要加入的队伍")
    os.environ[layout.PROFILE_ENV] = str(slot.state / "profile")
    os.environ[layout.ACCOUNT_ENV] = str(slot.uid)
    os.environ["R5C_PLAYER_NAME"] = name
    os.environ["R5C_ACCOUNT_ROLE"] = source.get("account_role", "standard")
    build_tree(slot)
    copied = inherit_profile(
        layout,
        layout.saved_games_respawn() / layout.PROFILE_DIRNAME,
        slot.state / "profile",
        slot.uid,
    )
    if video:
        adjust_video(slot.state / "profile/local/videoconfig.txt", video)
    print(f"已继承主客户端的 {len(copied)} 个设置文件", flush=True)

    from coordinator import RuntimeObserver, atomic_json, atomic_native_state
    from launcher import client, profile
    from worker import OwnedWorker

    stamp = time.strftime("%Y%m%d-%H%M%S")
    session = slot.logs / f"{stamp}-client{slot.index}"
    # 装备同步按固定层级回溯到会话目录，目录深度必须保持一致。
    run = session / f"coordinator/generation-1-{source['name']}"
    evidence = session / "client"
    for folder in (run, evidence / "userdir", layout.OODLE_STATE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    for stale in layout.OODLE_STATE_DIR.glob("codec-re*"):
        stale.unlink()
    (layout.OODLE_STATE_DIR / "live-codec.enabled").write_text("enabled\n")
    layout.GAMEINFO.write_bytes(profile.GAMEINFO_TEXT.encode("ascii"))
    queue, state = (
        session / "native-route.queue",
        session / "native-route-state.txt",
    )
    route = {
        **source,
        "queue": queue,
        "request": session / "native-route-request.json",
        "state": state,
        "cookie": uuid.uuid4().hex,
    }
    language = client.interface_language()
    env = client.client_environment(slot.tree, evidence, route, language)
    log = Path(env["CODEX_S31_PROBE_LOG"])
    args = client.client_arguments(
        evidence / "userdir", language, options=options
    )
    relay = game = watch = None
    try:
        game = client._ClientJobProcess(
            layout.CLIENT_EXE, args, slot.tree, env, show_window=True
        )
        atomic_native_state(state, game.pid, 0, source["name"], False)
        print(f"客户端 {slot.index} 已启动，PID {game.pid}", flush=True)

        def text():
            if not game.is_alive():
                raise RuntimeError(f"客户端退出，代码 {game.exit_code()}")
            return log.read_text("utf-8", "replace") if log.exists() else ""

        wait(
            lambda: "Winsock restricted to loopback port" in text(),
            120,
            "客户端网络初始化",
        )
        commands = session / "console.queue"
        patch_process(game.pid, slot.port, str(commands))
        relay = OwnedWorker(
            [
                sys.executable, "-B", "-X", "utf8", __file__, "relay",
                *slot.arguments(), "--name", name,
                "--out", run / "relay", "--stop-file", run / "relay-stop.request",
                "--stringtables", "--oodle-cache", layout.OODLE_STATE_DIR,
                "--complete-signon-transfer", "--local-client-metadata",
                "--extend-client-pdef", "--diagnostic-snapshot-outer",
                "--local-usermessages", "--client-tick-acks", "--client-moves",
                "--local-scriptremote", "--server-tails", "--snapshot-length24",
            ],
            slot.runtime / "relay",
            run / "relay-stdout.txt",
            run / "relay-stderr.txt",
            "relay",
        )  # fmt: skip

        def relay_ready():
            if not relay.assert_identity():
                raise RuntimeError(
                    (run / "relay-stderr.txt").read_text("utf-8", "replace")
                )
            return "READY" in (run / "relay-stdout.txt").read_text(
                "utf-8", "replace"
            )

        wait(relay_ready, 60, "中转程序就绪")
        watch = RuntimeObserver(game.pid, game.start_ticks, log)
        if early:
            print("等待服务端载入地图", flush=True)
            wait(lambda: relay_ready() and server_ready(), 300, "服务端载入地图")
            print("开始连接", flush=True)
        line = f"{route['cookie']} {game.pid} 1 connect\n"
        queue.with_suffix(".tmp").write_text(line, encoding="ascii")
        queue.with_suffix(".tmp").replace(queue)
        gate = f"LOCAL_LOBBY_NATIVE_GATE141 route={source['name']} pass=1"
        wait(
            lambda: relay_ready() and gate in text() and watch.signon() == 8,
            600,
            "加入靶场（首次会编译着色器）",
        )
        player = wait(
            lambda: next((p for p in humans() if p["name"] == name), None),
            30,
            "服务端出现第二名玩家",
        )
        # 大逃杀由游戏自己分队，全图在同一分层，不需要改。
        squad = None if early else join_squad(name, present[0])
        atomic_json(
            session / "client-native.json",
            {
                "pid": game.pid,
                "create_time": psutil.Process(game.pid).create_time(),
                "exe": str(layout.CLIENT_EXE),
                "player": name,
                "console": str(commands),
                "handle": player["handle"],
                "first_session": str(first),
            },
        )
        atomic_native_state(state, game.pid, 1, source["name"], True)
        if squad:
            print(f"已与 {present[0]} 同队同分层：", json.dumps(squad), flush=True)
        print("当前玩家：", json.dumps(humans()), flush=True)
        print(f"会话目录 {session}\n按 Ctrl+C 只退出这个客户端", flush=True)
        while not slot.stop.exists() and game.is_alive() and relay_ready():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("正在退出附加客户端", flush=True)
    finally:
        if watch:
            watch.close()
        with contextlib.suppress(OSError):
            atomic_native_state(
                state, game.pid if game else 0, 1, source["name"], False
            )
        try:
            if relay:
                relay.stop(run / "relay-stop.request")
        finally:
            if game:
                game.stop(graceful=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("join", "relay", "script"))
    parser.add_argument("--game", required=True, help="R5C-S31 游戏目录")
    parser.add_argument("--work", help="附加客户端目录，须与游戏同一磁盘")
    parser.add_argument("--index", type=int, default=2)
    parser.add_argument("--name")
    parser.add_argument("--options", default=OPTIONS)
    parser.add_argument("--video", default="", help="只改这个客户端的画质，如 mat_picmip=4,stream_memory=300000")
    parser.add_argument("--early", action="store_true", help="大逃杀：不等第一个客户端进局")
    if len(sys.argv) > 1 and sys.argv[1] == "script":
        # 辅助脚本自己的参数原样传递。
        head, rest = sys.argv[1:8], sys.argv[8:]
        a = parser.parse_args(head)
    else:
        a, rest = parser.parse_known_args()
    work = a.work or str(Path(a.game).resolve().parent / "r5c-clients")
    slot = Slot(a.game, work, a.index)
    name = a.name or f"Player{a.index}"
    if a.mode == "relay":
        run_relay(slot, name, rest)
    elif a.mode == "script":
        run_script(slot, rest)
    elif rest:
        parser.error("未知参数：" + " ".join(rest))
    else:
        join(slot, name, a.options.split(), a.early, a.video)


if __name__ == "__main__":
    main()
