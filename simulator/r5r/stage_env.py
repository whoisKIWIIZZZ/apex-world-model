"""R5Reloaded 的训练环境：服务端规则在 rl_api.nut，画面、键鼠、声音与 linux/squad_env.py 相同。

玩家 1–3 是甲队，4–6 是乙队。1v1 阶段三块场地同时各打一场（1 对 4、2 对 5、3 对 6），互相看不见也打不到。
"""

import itertools
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "linux"), str(HERE.parent / "rl"), str(HERE.parent)]
from kick import Kick  # noqa: E402
from rcon import Rcon  # noqa: E402
from clients import Client  # noqa: E402
from duel_env import CHECK_EVERY, Hands  # noqa: E402
from realtime_env import HZ, Camera  # noqa: E402
from sound import Recorder  # noqa: E402
from squad_env import SquadDuel  # noqa: E402
from squad_task import settled  # noqa: E402
from stages import KINDS, scope  # noqa: E402

COUNT = 6
TEAMS = (3, 2)
# 平地中心 (x, y, 地面高度, 半边长)，由 RL_Ground 扫描得到。
PADS = (
    (-2000, 3240, 192, 400), (2080, 3160, 192, 320), (2080, 3960, 192, 320), (-2000, 4040, 192, 320),
    (3600, 2280, 129, 240), (-3280, 2600, 129, 240), (-2320, 1480, 127, 240), (2400, 1480, 127, 240),
)  # fmt: skip
LEDGE = 1345  # 最后两块场地 y 在这以南有遮挡：一南一北就互相看不见、打不到
APART = ((3, 4, 5, 6, 7), (1, 5, 6, 7), (0, 1, 7))  # 每组内的场地两两看不见
OPEN = (0, 1, 2, 3)  # 放得下六个人的
BENCH = (2400, 1480, 127)  # 出局的人去这里站着，以上四块都看不见它
ENDS = ((-3224, 1380, 140, 0), (3236, 1380, 140, 180))  # 整图时两队的出生点
GUN = "mp_weapon_r97"
# 按住不会连发的枪，开火时反复点按
TAP = {"mp_weapon_" + n for n in ("semipistol", "wingman", "shotgun_pistol", "mastiff", "energy_shotgun", "hemlok", "pdw", "dmr")}
REST = 4  # 30 Hz 下每 4 步按一次


def split(pad, ends):
    """两人是否被场地里的遮挡隔开。ends 为双方 (x, y, …)。"""
    return pad in (6, 7) and (ends[0][1] < LEDGE) != (ends[1][1] < LEDGE)


class Arena:
    """经 RCON 中继调用服务端函数。一回合内只有一个线程使用。"""

    def __init__(self, folder):
        self.rcon, self.ids, self.rng = Rcon(str(Path(folder) / "rcon.sock")), itertools.count(1), random.Random(11)
        self.lanes = [0] * COUNT
        self.load()
        self.want = None  # 整图阶段两队相隔的路程；None 为从两端出生
        self.wait()
        self.rcon.script("RL_Train(true)")

    def load(self):
        data = json.loads((HERE / "sightlines.json").read_text())  # 前 8 个是 PADS，其余为实测站得住的点
        self.spots, self.sees = data["spots"], {tuple(p) for p in data["see"]}
        self.pairs = [(math.dist(self.spots[a], self.spots[b]), a, b) for a, b in self.sees]

        self.treks = json.loads((HERE / "treks.json").read_text())  # 各点之间绕路走的路程，见 treks.py
        safe = [k for k, p in enumerate(self.spots) if p[2] > 0 and not any(math.dist(p[:3], q[:3]) < 30 for q in self.spots[:k])]  # 中间的低槽有货运传送带，碰到就死
        self.mates = {k: [j for j in safe if j != k and (min(j, k), max(j, k)) in self.sees and 60 < math.dist(self.spots[j], self.spots[k]) < 450] for k in safe}
        self.camps = [k for k in safe if len(self.mates[k]) >= 2]

    def ways(self):
        """每人 (到最近对手的路程, 接下来该走到的点)，没有的不在里面。"""
        tag = f"RW{next(self.ids)}"
        self.rcon.script(f"RL_Way({tag[2:]})")
        for line in self.rcon.lines(0.5):
            if line.startswith(tag + "|"):
                return {int(f[0]) - 1: (float(f[1]), [float(v) for v in f[2:5]]) for f in (p.split(",") for p in line.strip().split("|")[1:])}
        return {}

    def wait(self, seconds=150):
        """等开场倒计时结束（比赛阶段 4）。倒计时里购买菜单本来就开着，操作也被锁住。"""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            tag = f"RL{next(self.ids)}|"
            self.rcon.script(f"RL_State({tag[2:-1]})")
            for line in self.rcon.lines(1.0):
                if line.startswith(tag):
                    if line.split("|")[2] == "4":
                        return
                    break
            time.sleep(0.5)
        raise RuntimeError("比赛一直没有开始")

    def read(self):
        """每人一行，顺序为玩家 1–6。回复随服务端的下一个时钟到达，约 20 次/秒。"""
        for _ in range(3):
            tag = f"RR{next(self.ids)}|"
            self.rcon.script(f"RL_Rows({tag[2:-1]})")
            for line in self.rcon.lines(1.0):
                if line.startswith(tag):
                    return self.parse(line)
                if "SCRIPT ERROR" in line:
                    raise RuntimeError(line[:300])
        raise RuntimeError("服务端没有回应")

    def parse(self, line):
        _, clock, *parts = line.split("|")
        found = {}
        for part in parts:
            f = part.split(",")
            found[int(f[0])] = f
        if missing := set(range(1, COUNT + 1)) - set(found):
            raise RuntimeError(f"玩家 {sorted(missing)} 不在场")
        rows = []
        for n in range(1, COUNT + 1):
            f = found[n]
            x, y, z, up, pitch, yaw = map(float, f[4:10])
            clip, dealt, taken, downs, see, near, money = map(int, f[10:17])
            clip = 1 if f[17].strip() == "mp_weapon_lstar" else clip  # 没有弹匣，不用换弹
            bits = lambda v: [k - 1 for k in range(1, COUNT + 1) if v >> k & 1]
            rows.append(dict(
                time=float(clock), pos=[x, y, z], eye=[x, y, z + up], angles=[pitch, yaw], left=int(f[3]), out=f[2] == "1", team=int(f[1]),
                dealt=dealt, taken=taken, downs=downs, see=bits(see), near=bits(near), clip=clip, money=money, gun=f[17].strip(), lane=self.lanes[n - 1],
                health=int(f[18]), shield=int(f[19]), batteries=int(f[20]), kits=int(f[21]),
            ))  # fmt: skip
        return rows

    def put(self, i, lane, x, y, z, yaw, gun=GUN):
        self.lanes[i] = lane
        self.rcon.script(f'RL_Put({i + 1},{TEAMS[i // 3]},{lane},{x:.0f},{y:.0f},{z + 1},{yaw % 360:.1f},"{gun}")')

    def stock(self, i, batteries, kits):
        self.rcon.script(f"RL_Stock({i + 1},{batteries},{kits})")

    def hurt(self, i, health, shield):
        self.rcon.script(f"RL_Hurt({i + 1},{health},{shield})")

    def face_off(self):
        """标定鼠标延迟时各站一块场地。"""
        for i in range(COUNT):
            x, y, z, _ = PADS[i]
            if i == 4:  # 第 5 块场地朝这个方向几乎没有纹理，画面位移测不准；改站 1 号侧面
                x, y, z = PADS[0][0], PADS[0][1] + 300, PADS[0][2]
            self.put(i, i + 1, x, y, z, 0)

    def bench(self, who):
        x, y, z = BENCH
        for i in who:
            self.rcon.script(f"RL_Out({i + 1},{x},{y + 60 * i - 150},{z + 1})")

    def lanes_at(self, wants):
        """为三块场地各找一对互相看得见、相距约为 wants 的站位，三块之间互相看不见。返回 [(甲, 乙), …]，各为 (x, y, 地面高度)。"""
        rng, spots, sees = self.rng, self.spots, self.sees
        for shrink in range(40):
            options = []
            for want in wants:
                want *= 0.93 ** (shrink // 2)  # 找不到就稍微近一点
                near = [(p, p) for p in range(len(PADS)) if want <= 2 * PADS[p][3] - 40]
                options.append([(d, a, b) for d, a, b in self.pairs if 0.88 * want <= d <= 1.08 * want] if want > 420 else [(want, a, b) for a, b in near])
            if not all(options):
                continue
            for _ in range(150):
                picks = [rng.choice(o) for o in options]
                if all(a != b and (min(a, b), max(a, b)) not in sees for i, j in ((0, 1), (0, 2), (1, 2)) for a in picks[i][1:] for b in picks[j][1:]):
                    break
            else:
                continue
            out = []
            for d, a, b in picks:
                if a == b:  # 同一块平地上相对而立
                    x, y, z, half = PADS[a]
                    while True:
                        way = rng.uniform(0, 2 * math.pi)
                        c, s = math.cos(way), math.sin(way)
                        reach = min(d / 2, half / max(abs(c), abs(s)) - 20)
                        ends = ((x - reach * c, y - reach * s, z), (x + reach * c, y + reach * s, z))
                        if not split(a, ends):
                            break
                    out.append(ends)
                else:
                    out.append(tuple(map(tuple, (spots[a], spots[b]) if rng.random() < 0.5 else (spots[b], spots[a]))))
            return out
        raise RuntimeError(f"找不到互不可见的三块场地：{wants}")

    def deal_far(self, stage, reach):
        """每块场地随机一类枪和距离，双方各随机拿一把。返回 (每人的枪, [(种类, 实际距离, 是否在最远一段), …])。"""
        draws = [reach.draw(self.rng) for _ in range(3)]
        guns, facts = [GUN] * COUNT, []
        for k, ((kind, _, edge), ends) in enumerate(zip(draws, self.lanes_at([d[1] for d in draws]))):
            facts.append((kind, round(math.dist(*ends)), edge))
            for team in (0, 1):
                (x, y, z), (tx, ty, _) = ends[team], ends[1 - team]
                i = k + 3 * team
                guns[i] = "mp_weapon_" + self.rng.choice(KINDS[kind][3])
                turn = self.rng.choice((-1, 1)) * self.rng.uniform(*stage.spread)
                self.put(i, k + 1, x, y, z + 1, math.degrees(math.atan2(ty - y, tx - x)) + turn, guns[i])
        return guns, facts

    def deal_trek(self, guns):
        """两队各聚在一处，路程约为 self.want。朝向大致对着对手，偏 60° 以内。"""
        rng = self.rng
        pairs = [(a, b) for a in self.camps for b in self.camps if 0.85 * self.want <= self.treks[a][b] <= 1.15 * self.want and math.dist(self.spots[a], self.spots[b]) > 500 and all(sum(math.dist(self.spots[s], self.spots[p]) < math.dist(self.spots[s], self.spots[q]) for s in self.mates[p]) >= 2 for p, q in ((a, b), (b, a)))]
        a, b = rng.choice(pairs)
        nearer = lambda s, own, other: math.dist(self.spots[s], self.spots[own]) < math.dist(self.spots[s], self.spots[other])
        for team, (here, there) in enumerate(((a, b), (b, a))):
            (x, y, *_), (tx, ty, *_) = self.spots[here], self.spots[there]
            own = [s for s in self.mates[here] if nearer(s, here, there)]  # 离自己这边更近的点，两队不会混在一起
            for k, s in enumerate((here, *rng.sample(own, 2))):
                px, py, z, *_ = self.spots[s]
                self.put(k + 3 * team, 1, px, py, z + 1, math.degrees(math.atan2(ty - y, tx - x)) + rng.uniform(-60, 60), guns[k + 3 * team])
        return self.treks[a][b]

    def deal(self, stage, guns):
        """按阶段摆人。返回两队距离。"""
        rng = self.rng
        gap = rng.uniform(*stage.gap)
        turn = lambda: rng.choice((-1, 1)) * rng.uniform(*stage.spread)
        if stage.wide:
            if self.want:
                return self.deal_trek(guns)
            flip = rng.random() < 0.5
            for i in range(COUNT):
                x, y, z, yaw = ENDS[(i // 3) ^ flip]
                self.put(i, 1, x + rng.uniform(-20, 20), y + (i % 3 - 1) * 70, z, yaw, guns[i])
            return abs(ENDS[0][0] - ENDS[1][0])
        pads = [rng.choice(OPEN)] * 3 if stage.each == 3 else rng.sample(rng.choice(APART), 3)
        way = rng.uniform(0, 360)  # 两队连线的方向；每块场地另外随机
        for k in range(3):
            x, y, z, half = PADS[pads[k]]
            while True:
                if stage.each == 1:
                    way = rng.uniform(0, 360)
                c, s = math.cos(math.radians(way)), math.sin(math.radians(way))
                reach = min(gap / 2, half / max(abs(c), abs(s)) - 20)
                aside = (k - 1) * 90 if stage.each == 3 else rng.uniform(-30, 30)
                ends = [(x + sign * reach * c - aside * s, y + sign * reach * s + aside * c) for sign in (-1, 1)]
                ends = [tuple(min(max(v, m - half), m + half) for v, m in zip(e, (x, y))) for e in ends]
                if stage.each == 3 or not split(pads[k], ends):
                    break
            for team, (px, py) in enumerate(ends):
                i = k + 3 * team
                self.put(i, 1 if stage.each == 3 else k + 1, px, py, z, way + (0 if team == 0 else 180) + turn(), guns[i])
        return gap


class StageEnv(SquadDuel):
    def __init__(self, folder, size):
        self.folder = Path(folder)
        self.scene = Arena(folder)
        self.clients = [Client(folder, n) for n in range(1, COUNT + 1)]
        self.hands = [Hands(c, max(1, 60 // HZ)) for c in self.clients]
        self.cameras = [Camera(c, size) for c in self.clients]
        self.ears = [Recorder(folder, n) for n in range(1, COUNT + 1)]
        self.size, self.count, self.round = size, COUNT, 0
        self.frames = [0] * COUNT
        self.owed = [[0.0, 0.0] for _ in range(COUNT)]
        self.due, self.beat, self.beats = 0.0, self.folder / "training", 0
        self.history, self.watcher, self.error = [], None, None
        self.over = threading.Event()
        self.rng, self.strafe = random.Random(5), {}
        logs = os.environ.get("R5C_LOGS")  # 客户端日志的目录，里面每个会话一个子目录
        self.kick, self.late = Kick(logs, COUNT) if logs else None, 0

    def recoil(self, until):
        if not self.kick:
            return False
        if self.kick.wait(until):
            self.late = 0
        else:
            self.late += 1
            if self.late >= 5:  # 没有后坐力的标签会教它不压枪，宁可停下来
                raise RuntimeError("连续五回合读不到后坐力日志")
            print("后坐力日志没到齐，第", self.late, "次", flush=True)
        return True

    def note(self, rows):
        """本场地已分出胜负的人不再收集数据。"""
        for i, r in enumerate(rows):
            r["rest"] = bool(settled(rows, i))
        return rows

    def watch(self):
        benched, asked = set(), 0.0
        try:
            while not self.over.is_set():
                rows = self.note(self.scene.read())
                if self.stage.wide and time.monotonic() - asked > 0.25:
                    asked, self.routes = time.monotonic(), self.scene.ways()
                for i, (far, spot) in self.routes.items():
                    rows[i]["trek"], rows[i]["way"] = far, spot
                mark = time.monotonic()
                for hand, r in zip(self.hands, rows):
                    if not r["out"]:
                        hand.correct(mark, r["angles"])
                self.history.append((mark, rows))
                if all(r["rest"] for r in rows) or rows[0]["time"] - self.start >= self.stage.deadline:
                    self.over.set()
                elif self.stage.each > 1 and (new := {i for i, r in enumerate(rows) if r["out"]} - benched):
                    self.scene.bench(new)
                    benched |= new
        except Exception as exc:
            self.error = exc
            self.over.set()

    def reset(self, stage, guns, stock=None, reach=None):
        """stock 为每人带的 (大电, 大药)；reach 见 stages.Reach，给出时枪和距离由它决定。"""
        if self.round % CHECK_EVERY == 0:
            self.calibrate()
        self.release()
        self.taps = ()
        self.owed = [[0.0, 0.0] for _ in self.hands]
        self.round += 1
        self.stage, self.facts = stage, None
        for left in (2, 1, 0):  # 偶尔有人一出生就死，原因未明：换场地重摆
            if reach:
                guns, self.facts = self.scene.deal_far(stage, reach)
                gap = sum(f[1] for f in self.facts) / 3
            else:
                gap = self.scene.deal(stage, guns)
            for i, have in enumerate(stock or [(0, 0)] * COUNT):
                self.scene.stock(i, *have)
            time.sleep(0.8)
            rows = self.scene.read()
            bad = [r for r in rows if r["out"] or r["left"] < 150 or (r["clip"] <= 0 and r["gun"] == GUN)]
            blind = [k for k in range(3) if stage.each == 1 and k + 3 not in rows[k]["see"]]
            if not bad and not blind:
                break
            if not bad:  # 隔着东西就换个位置；三次都这样也照常开始
                print("互相看不见，重摆", [(rows[k]["pos"], rows[k + 3]["pos"]) for k in blind], flush=True)
                continue
            print("开局异常", [(r["pos"], r["left"], r["gun"]) for r in bad], flush=True)
            if not left:
                raise RuntimeError(f"对战初始状态异常：{bad[0]}")
        self.guns = guns
        for hand, gun, r in zip(self.hands, guns, rows):
            hand.power, hand.rise, hand.steady = scope(gun)
            hand.anchor(r["angles"])
        self.start = rows[0]["time"]
        self.history = [(time.monotonic(), self.note(rows))]
        self.routes = {}
        self.over.clear()
        self.watcher = threading.Thread(target=self.watch, daemon=True)
        self.watcher.start()
        self.due = time.monotonic()
        return gap

    def act(self, actions, k, armed=(True,) * COUNT):
        if k % REST >= REST // 2:  # 松开扳机（动作 3 为不按）
            actions = [[*a[:3], 3, *a[4:]] if a[3] == 1 and g in TAP else a for a, g in zip(actions, self.guns)]
        super().act(actions, k, armed)

    def tap(self, keys):
        """每人点按一个键（None 为不按）。按下后至少跨过两帧。"""
        for c, k in zip(self.clients, keys):
            c.act([k] if k else [])
        time.sleep(0.07)
        for c in self.clients:
            c.act([])
        time.sleep(0.12)

    def buy(self, money, lists):
        """发钱、打开真正的购买菜单，用数字键逐件买（类别、第几个，买完按 E 回到类别）。返回买完后每人的状态。

        lists 为每人要买的 [(类别, 第几个), …]。不存在的格子会让客户端脚本报错掉线，所以只接受菜单里有的。"""
        self.release()
        self.beat.touch()
        for i, m in enumerate(money):
            self.scene.rcon.script(f"RL_Shop({i + 1},{int(m)})")
        time.sleep(0.45)
        for n in range(max(map(len, lists))):
            if n:
                self.tap(["E" if len(l) > n else None for l in lists])
            for k in (0, 1):
                self.tap([str(l[n][k]) if len(l) > n else None for l in lists])
        time.sleep(0.15)
        rows = self.scene.read()
        for i in range(COUNT):
            self.scene.rcon.script(f"RL_Close({i + 1})")
        time.sleep(0.2)
        return rows

    def ward(self):
        """单独练打药：六人各占一块场地，随机受伤，各有两份大电、大药。"""
        self.release()
        for i in range(COUNT):
            x, y, z, _ = PADS[i]
            self.scene.put(i, i + 1, x, y, z, self.rng.uniform(0, 360))
            self.scene.stock(i, 2, 2)
        time.sleep(0.4)
        for i in range(COUNT):
            self.scene.hurt(i, self.rng.choice((100, 100, 70, 40, 20)), self.rng.choice((50, 25, 0, 0)))
        time.sleep(0.2)
        return self.scene.read()


def connect(size):
    return StageEnv(os.environ["R5C_FRAMES"], size)
