"""分阶段训练：买枪 → 站着瞄准 → 走动对枪 → 换枪换距离 → 转身找人 → 受伤打药 → 买枪对枪 → 3v3 空地 → 3v3 整图。

网络和 PPO 沿用小队训练器；1v1 阶段三块场地同时打，六个客户端全部产出数据。阶段定义见 stages.py，买枪见 shop.py，
打药见 medic.py。R5C_ORDERS 设为 orders.py 训练出的存档后，帧目录里的 orders.json 可以用文字指定某人下一回合起买什么。
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from duel_realtime import CAPACITY, RUN, TOTAL, Encoder
from medic import TICK, Medic, Patient
from realtime_env import HZ
from shop import GEAR, GUNS, NAMES, RICH, Shopper, worth
from squad_env import IDLE
from squad_task import LIFE, STEADY, dance, facing, settled, side, turned
from squad_train import BATCH, COUNT, SquadTrainer
from stages import KIND, STAGES, Ladder, Reach, Trek, zooms
from trail import approach
from vision import HEIGHT, WIDTH

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r5r"))
from stage_env import GUN, connect  # noqa: E402

KEYS = dict(battery="8", kit="6", holster="1")  # 与 duel_env.KEYS 相同
QUICK = 1.5  # 转身阶段：这么多秒内稳定面对对手算达标
SELF, SCRIPT = 0.85, 0.15
OWN = 0.3  # 买枪对枪之后的各阶段，仍有这么多回合直接随机发枪
DANCE = float(os.environ.get("R5C_DANCE", 0))  # 看得见对手时，一直横移每秒加多少、站着不动每秒扣多少
RUN_GUN = float(os.environ.get("R5C_RUN_GUN", 0))  # 横移中造成的伤害多给几成


class StageTrainer(SquadTrainer):
    def __init__(self, env, encoder):
        super().__init__(env, encoder)
        self.reach = Reach()
        if (saved := os.environ.get("R5C_REACH")) and Path(saved).exists():
            self.reach.level.update(json.loads(Path(saved).read_text()))
        self.ladder = Ladder(int(os.environ.get("R5C_STAGE", 1)) - 1)
        self.shopper = Shopper()
        self.medic, self.patients, self.scripted = Medic(), [], []
        self.trek = Trek(float(os.environ.get("R5C_TREK", 0)))
        self.bought, self.orders, self.heard = None, None, {}
        if path := os.environ.get("R5C_ORDERS"):
            from orders import Orders

            self.orders = Orders(path)

    # ---- 买东西 ----
    def told(self):
        """{玩家下标: 按文字指令要买的东西}。读不懂或没有指令时为空。"""
        path = self.env.folder / "orders.json"
        if not self.orders or not path.exists():
            return {}
        out = {}
        for n, words in json.loads(path.read_text()).items():
            if words not in self.heard:
                self.heard[words] = self.orders.goods_for(words)
                print("order", n, words, "→", [g[2] for g in self.heard[words]] or "没听懂", flush=True)
            if self.heard[words]:
                out[int(n) - 1] = self.heard[words]
        return out

    def purchase(self, heal=False, own=True):
        """各自看钱选（own 为假时没有指令的人不买），用键盘买。有文字指令的人发足钱、照指令买。"""
        told = self.told()
        money = self.rng.integers(0, RICH + 1, COUNT) // 50 * 50
        picks = self.shopper.choose(money, heal=heal)
        lists = [[GUNS[g], *((*x, "", 1000) for x in GEAR[e])] if own else [] for g, e in picks]
        for i, goods in told.items():
            lists[i], money[i] = goods, max(money[i], sum(g[3] for g in goods))
        rows = self.env.buy(money, [[g[:2] for g in l] for l in lists])
        right = []
        for m, goods, r in zip(money, lists, rows):  # 菜单有没有照办：买得起的都扣了钱，枪也对
            rest, gun = m, "-"
            for g in goods:
                if g[3] <= rest:
                    rest, gun = rest - g[3], g[2] if g[0] < 7 else gun
            right.append(bool(r["money"] == rest and r["gun"] == gun))
        return dict(
            money=money, picks=picks, right=right, told=told, own=[own and i not in told for i in range(COUNT)],
            guns=[r["gun"] if r["gun"] in NAMES else NAMES[0] if own else GUN for r in rows], stock=[(r["batteries"], r["kits"]) for r in rows],
        )  # fmt: skip

    def study(self, got, results):
        """只用自己选的那些学。"""
        keep = [i for i in range(COUNT) if got["own"][i]]
        if keep:
            self.shopper.learn(got["money"][keep], got["picks"][keep], [results[i] for i in keep])

    def shop_class(self):
        """第一阶段：只练买枪，不打。"""
        began, rounds, faults = time.monotonic(), 0, 0
        while self.ladder.at == 0:
            got = self.purchase()
            marks = [worth(m, g) if ok else 0.0 for m, (g, _), ok in zip(got["money"], got["picks"], got["right"])]
            self.study(got, marks)
            faults += got["right"].count(False)
            rounds += 1
            done = self.ladder.record(0, [x for x, mine in zip(marks, got["own"]) if mine])
            if rounds % 10 == 0 or done:
                print("shop", json.dumps(dict(
                    rounds=rounds, seconds=round(time.monotonic() - began), grade=round(self.ladder.mean(0), 2), heat=round(self.shopper.heat, 2),
                    menu_faults=faults, choice=self.shopper.table(),
                ), ensure_ascii=False), flush=True)  # fmt: skip
        torch.save(self.shopper.net.state_dict(), RUN / "shop.pt")
        print(f"第 1 阶段“买枪”通过，{rounds * COUNT} 次购买，用时 {time.monotonic() - began:.0f} 秒", flush=True)

    # ---- 打药 ----
    def heal_class(self):
        """单独练打药：没有敌人，受伤后把该打的药打完。成绩为补回的比例。"""
        level, began, rounds = self.ladder.at, time.monotonic(), 0
        need = lambda r: 100 - r["health"] + 50 - r["shield"]
        while self.ladder.at == level:
            rows = self.env.ward()
            self.env.beat.touch()
            first, people, start = rows, [Patient(self.medic) for _ in range(COUNT)], time.monotonic()
            due = start
            while time.monotonic() - start < STAGES[level].deadline:
                keys = [p.tick(r, False, time.monotonic()) for p, r in zip(people, rows)]
                if any(keys):
                    self.env.tap([k and KEYS[k] for k in keys])
                if not any(p.kind or p.last for p in people):
                    break
                due += TICK
                time.sleep(max(0.0, due - time.monotonic()))
                rows = self.env.scene.read()
            for p in people:
                p.close(0.0)
            loss = self.medic.learn(200)
            marks = [1 - need(b) / need(a) for a, b in zip(first, rows) if need(a) > 25]
            rounds += 1
            done = self.ladder.record(level, marks)
            if rounds % 5 == 0 or done:
                print("heal", json.dumps(dict(
                    rounds=rounds, seconds=round(time.monotonic() - began), grade=round(self.ladder.mean(level), 2), used=sum(p.used for p in people),
                    dropped=sum(p.dropped for p in people), chance=round(self.medic.chance, 3), loss=loss and round(loss, 3), choice=self.medic.table(),
                ), ensure_ascii=False), flush=True)  # fmt: skip
        torch.save(self.medic.net.state_dict(), RUN / "medic.pt")
        print(f"第 {level + 1} 阶段“{STAGES[level].name}”通过，{rounds} 轮，用时 {time.monotonic() - began:.0f} 秒", flush=True)
        self.shopper.restart()

    def assist(self, k, rows, sight, living, sent):
        """对枪时每 TICK 秒决定一次要不要打药；打药期间不开火、不开镜。"""
        if not self.patients:
            return [False] * COUNT
        if k % self.every == 0:
            now = time.monotonic()
            self.env.taps = [() if not living[i] or i in self.scripted else (key,) if (key := p.tick(rows[i], bool(sight[i] > 0.5), now)) else () for i, p in enumerate(self.patients)]
        elif k % self.every == 3:  # 按住三步
            self.env.taps = ()
        busy = [bool(p.kind) for p in self.patients]
        for i, b in enumerate(busy):
            if b:
                sent[i][3], sent[i][4] = IDLE[3], IDLE[4]
        return busy

    # ---- 对枪 ----
    def begin(self, kind):
        self.paces = []
        self.index = 1 if self.ladder.at == 0 else self.ladder.pick(self.rng)
        if kind == "first":  # 与起点模型比较时固定用当前阶段
            self.index = max(1, self.ladder.at)
        if not STAGES[self.index].fight:  # 打药课在两批数据之间单独上
            self.index -= 1
        stage = self.stage = STAGES[self.index]
        self.roam = stage.wide
        self.env.scene.want = self.trek.draw(self.rng) if stage.wide else None
        mine = self.round % 2
        self.scripted = [i for i in range(COUNT) if kind == "script" and side(i, COUNT) != mine]
        self.sway = bool(self.rng.random() < stage.sway)
        self.still, self.bought, guns, stock = stage.still, None, [GUN] * COUNT, None
        if stage.guns:
            guns = [str(g) for g in self.rng.choice(NAMES, COUNT)]
        if stage.heal:
            stock = [tuple(int(x) for x in self.rng.integers(0, 3, 2)) for _ in range(COUNT)]
        own = stage.shop and kind != "first" and self.rng.random() > OWN
        if own or kind != "first" and self.told():
            self.bought = self.purchase(stage.heal, own)
            guns = [have if own or i in self.bought["told"] else old for i, (have, old) in enumerate(zip(self.bought["guns"], guns))]
            stock = [have if own or i in self.bought["told"] else old for i, (have, old) in enumerate(zip(self.bought["stock"], stock or [(0, 0)] * COUNT))]
        self.guns, self.every = guns, round(TICK * HZ)
        self.patients = [Patient(self.medic) for _ in range(COUNT)] if stock and any(map(any, stock)) else []
        gap = self.env.reset(stage, guns, stock, self.reach if stage.far and not (self.bought and self.bought["told"]) else None)
        self.guns = self.env.guns
        self.hip = [not zooms(g) for g in self.guns]
        return gap

    def extra(self, old, new):
        """看见对手时横移加分、站着扣分，横移中打中人多给；离得比枪适合的距离远时走近加分；整图阶段还没看见人时，沿真实路线每走近 500 单位 +1，站着不动扣分。"""
        out = np.zeros(COUNT)
        for i, (a, b) in enumerate(zip(old, new)):
            if self.still or a["out"] or b["out"] or b.get("rest"):
                continue
            out[i] += approach(a, b, [new[j]["pos"] for j in b["see"]], KIND.get(b["gun"], "步枪机枪")) / 300
            pace = dance(a, b, [new[j] for j in b["see"]])
            if pace is not None:
                out[i] += (3 if self.stage.sway else 1) * DANCE * (b["time"] - a["time"]) * (2 * pace - 1) + RUN_GUN * pace * (b["dealt"] - a["dealt"]) / 50
                self.paces.append((pace, b["eye"][2] - b["pos"][2] < 50, abs(b["pos"][2] - a["pos"][2]) > 3))
        if self.stage.wide:
            for i, (a, b) in enumerate(zip(old, new)):
                if a["out"] or b["out"] or b["see"]:
                    continue
                if "trek" in a and "trek" in b and abs(a["trek"] - b["trek"]) < 300:  # 沿路线走近；跳变是换了目标
                    out[i] += (a["trek"] - b["trek"]) / 500
                if math.dist(a["pos"], b["pos"]) < 40 * (b["time"] - a["time"]):  # 站着不动
                    out[i] -= 0.5 * (b["time"] - a["time"])
        return out

    def after(self, kind, metrics):
        history = self.env.history
        final, begin = history[-1][1], history[0][0]
        lanes = list({r["lane"]: i for i, r in enumerate(final)}.values())
        decided = [abs(settled(final, i)) for i in lanes]
        faced = []
        for i in range(COUNT):
            good = [facing(rows, i) and abs(turned(rows[i], rows[min(rows[i]["see"], key=lambda j: abs(turned(rows[i], rows[j])))])) < 45 for _, rows in history]
            at = next((k for k in range(len(good) - STEADY + 1) if all(good[k : k + STEADY])), None)
            faced.append(None if at is None else round(history[at][0] - begin, 2))
        if self.bought:
            self.study(self.bought, [min(1.0, max(0.0, 0.5 + (r["dealt"] - r["taken"]) / (2 * LIFE))) for r in final])
        for i, p in enumerate(self.patients):
            p.close(2.0 * settled(final, i))
        if facts := self.env.facts:
            for lane, (who, far, edge) in enumerate(facts):
                if edge and kind == "self":
                    self.reach.record(who, abs(settled(final, lane)))
            (RUN / "reach.json").write_text(json.dumps(self.reach.level, ensure_ascii=False))
            metrics.update(lanes=[f"{who} {far}" for who, far, _ in facts], reach={k: round(self.reach.top(k)) for k in self.reach.level})
        metrics.update(healed=sum(p.used for p in self.patients), dropped=sum(p.dropped for p in self.patients), stage=self.index + 1, name=self.stage.name, decided=decided, first_faced=faced, guns=[g[10:] for g in self.guns], told=sorted(i + 1 for i in self.bought["told"]) if self.bought else [])
        grades = [float(t is not None and t <= QUICK) for t in faced] if self.stage.grade == "faced" else [self.reach.mean()] * 3 if self.stage.grade == "reach" else decided
        if self.stage.grade == "dance":  # 横移够快时分出的胜负才算；程序安排走位的回合不算成绩
            metrics["body"] = np.mean(self.paces, 0).round(2).tolist() if self.paces else None
            grades = [d * float(bool(self.paces) and np.mean([p[0] for p in self.paces]) >= 0.65) for d in decided]
        if kind == "self" and not self.sway and self.ladder.record(self.index, grades):
            torch.save(self.agent.state_dict(), RUN / f"stage{self.index + 1}.pt")
            print(f"第 {self.index + 1} 阶段“{self.stage.name}”通过，进入“{STAGES[self.ladder.at].name}”", flush=True)
            if STAGES[self.ladder.at].shop:
                self.shopper.restart()
        if self.stage.wide:
            met = any(r["dealt"] for r in final)
            metrics.update(met=met, trek=round(self.trek.far()))
            if kind == "self":
                self.trek.record(met)
        metrics["grade"] = round(self.ladder.mean(), 2)
        metrics["body"] = np.mean(self.paces, 0).round(2).tolist() if self.paces else None  # 看得见对手时：横移快慢、蹲的比例、离地的比例

    def choose(self):
        kind = super().choose()
        return "self" if kind == "past" and self.updates < 5 else kind

    def fit(self):
        if self.ladder.at == 0:
            self.shop_class()
        elif (saved := os.environ.get("R5C_SHOP")) and Path(saved).exists():
            self.shopper.restore(saved)
        if (saved := os.environ.get("R5C_MEDIC")) and Path(saved).exists():
            self.medic.restore(saved)
        opening = ["first", "script"]
        while self.steps < TOTAL:
            if STAGES[self.ladder.at].grade == "healed":
                self.heal_class()
            tracks, frames = [], 0
            longest = lambda: round(max(s.deadline for s in STAGES[1 : max(2, self.ladder.at + 1)]) * HZ * COUNT * 1.1)
            while frames < BATCH and frames + longest() < CAPACITY:
                kind = opening.pop() if opening else "first" if self.round % 20 == 0 else self.choose()
                got, metrics = self.play(kind, frames)
                self.after(kind, metrics)
                tracks += got
                frames += COUNT * metrics["frames"]
                self.steps += sum(len(t["now"]) for t in got)
                print("round", json.dumps(metrics, ensure_ascii=False), flush=True)
            began = time.monotonic()
            row = self.update(tracks)
            row.update(stage=f"第{self.ladder.at + 1}阶段 {STAGES[self.ladder.at].name} {self.ladder.mean():.2f}/{STAGES[self.ladder.at].goal}", update_s=round(time.monotonic() - began, 1))
            if STAGES[self.ladder.at].heal:
                self.medic.learn(200)
                row.update(shop=self.shopper.table(heal=True), medic=self.medic.table())
                torch.save(self.medic.net.state_dict(), RUN / "medic.pt")
                torch.save(self.shopper.net.state_dict(), RUN / "shop.pt")
            with (RUN / "updates.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[jb] progress {self.steps}/{TOTAL} {row}", flush=True)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("CUDA", torch.cuda.get_device_name(0), "run", RUN, HZ, "Hz", flush=True)
    encoder = Encoder()
    encoder.encode_pair([np.zeros((HEIGHT, WIDTH, 3), np.uint8)] * COUNT)
    RUN.mkdir(parents=True)
    StageTrainer(connect((WIDTH, HEIGHT)), encoder).fit()


if __name__ == "__main__":
    main()
