"""小队自博弈（2v2、3v3），默认 30 Hz。所有人共用一份策略，各看自己的画面、听自己的声音。

在双人训练器上改动三处：
- 监督里“看得见的目标”只算敌人。队友在画面里而没有敌人时，正确答案是“没看见”，由此学会分清敌我；
  画面里有几个敌人时，准星对离画面中心最近的那个。
- 价值由单独的网络按全局状态给出（squad_task.overview），只在训练时使用。
- 奖励以全队为主。对手混用自己、过去的存档和脚本。
"""

import copy
import json
import math
import os
import time
from collections import Counter, deque
from pathlib import Path

import duel_realtime as base
import numpy as np
import torch
from duel_realtime import (
    ACTED, BACK, BANDS, CAPACITY, GAMMA, HEARD, LAMBDA, RUN, SEEK, SHAKE, TOTAL, TURNS, Encoder, Fast, Memory, draw, masks,
)  # fmt: skip
from actions import ACTIONS
from duel_env import turn_scale
from seek import Lead
from realtime_env import HZ, SEEK_HOLD
from squad_env import IDLE, connect
from squad_task import DEADLINE, LIFE, OVERVIEW, aims, astray, ending, facing, left, moment, group, outcome, overview, settled, side, struck, winner
from trail import PLACE, SPAN, Trail, lesson, place
from talk import EVERY, FACTS, MATES, SLOT, Board, Talk
from torch import nn
from vision import FOCAL, GRID, HEIGHT, SCALE, WIDTH, ZOOM_FOCAL

EACH = int(os.environ.get("R5C_EACH", 2))
COUNT = 2 * EACH
GAP = (300.0, 480.0)
PULL = float(os.environ.get("R5C_PULL", 0))  # 开火且准星偏高时，每往下拉 1° 的奖励；往上同样扣，来回晃得不到好处
LEAD = float(os.environ.get("R5C_LEAD", 0))  # 按对手横移的速度提前瞄多少秒
MISS = float(os.environ.get("R5C_MISS", 0))  # 开火时每秒最多扣多少，与准星偏出身体的距离成正比
SWITCH = float(os.environ.get("R5C_SWITCH", 0))  # 每开或关一次镜扣多少
TURN = float(os.environ.get("R5C_SPREAD", 30))  # 出生朝向最多偏多少度
PAST, SCRIPT = 0.2, 0.15  # 对手是过去的存档、脚本的回合比例
LONGEST = round(DEADLINE * HZ * COUNT) + 2 * COUNT
BATCH = 4500
TALK = os.environ.get("R5C_TALK") == "1"  # 队友之间用便签交流，见 talk.py
MUTE = 0.3  # 自博弈里这么多回合让随机一队看不到便签，用来比较交流有没有用
WON = {1: 1, -1: 0, 0: None}
KEEP_EVERY = 10  # 每这么多次更新存一份到对手池
# 横移用的动作：左、右，各带跳、带蹲
SWAY = [ACTIONS[0].index(m) if m in ACTIONS[0] else ACTIONS[0].index(m[:1]) for m in (("left",), ("right",), ("left", "jump"), ("right", "jump"), ("left", "crouch"), ("right", "crouch"))]
SIDE = {m: k % 2 for k, m in enumerate(SWAY)}


class SquadTrainer(base.Trainer):
    def __init__(self, env, encoder):
        super().__init__(env, encoder)
        self.roam = False  # 整图阶段：要自己走到对手那里
        torch.manual_seed(42)
        for agent in (self.agent, self.initial):
            agent.trail = Trail(sum(base.HEADS)).cuda()
        if (saved := os.environ.get("R5C_RESUME")) and Path(saved).exists():
            if old := {k[6:]: v for k, v in torch.load(saved, weights_only=True, map_location="cuda").items() if k.startswith("trail.")}:
                self.agent.trail.load_state_dict(old)
        self.initial.trail.load_state_dict(self.agent.trail.state_dict())
        self.walker = torch.optim.Adam(self.agent.trail.parameters(), 1e-3)
        self.places = torch.zeros((CAPACITY, PLACE), device="cuda")
        self.bases = torch.zeros((CAPACITY, sum(base.HEADS)), device="cuda")  # 加上走路修正之前的打分
        self.walks = deque(maxlen=30)  # 老师的示范：(处境, 原来的打分, 各动作头该选什么)
        if TALK:
            for agent in (self.agent, self.initial):
                agent.talk = Talk(GRID[2], sum(base.HEADS)).cuda()
            if (saved := os.environ.get("R5C_RESUME")) and Path(saved).exists():
                old = {k[5:]: v for k, v in torch.load(saved, weights_only=True, map_location="cuda").items() if k.startswith("talk.")}
                if old:
                    self.agent.talk.load_state_dict(old)
            self.initial.talk.load_state_dict(self.agent.talk.state_dict())
            self.facts = torch.zeros((CAPACITY, MATES, FACTS), device="cuda")
            self.slots = torch.zeros((CAPACITY, MATES, SLOT), device="cuda")
            self.writers = torch.full((CAPACITY, MATES), -1, device="cuda")  # 便签是队友看着哪一帧写的
        self.judge = nn.Sequential(nn.Linear(OVERVIEW, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1)).cuda()
        if (saved := os.environ.get("R5C_JUDGE")) and Path(saved).exists():
            self.judge.load_state_dict(torch.load(saved, weights_only=True))
        rate = float(os.environ.get("R5C_LR", 1e-4))
        # 识别部分只由监督训练，可以学得快；策略部分慢慢来。
        sees = [*self.agent.eyes.localizer.parameters(), *self.agent.sight.parameters(), *self.agent.hits.parameters()]
        rest = [p for p in self.agent.parameters() if not any(p is q for q in sees)]
        self.optimizer = torch.optim.Adam([
            dict(params=rest, lr=rate), dict(params=sees, lr=1e-3), dict(params=list(self.judge.parameters()), lr=5e-4),
        ], eps=1e-5)  # fmt: skip
        self.replay, self.drills = deque(maxlen=14), int(os.environ.get("R5C_DRILLS", 200))
        self.states = torch.zeros((CAPACITY, OVERVIEW), device="cuda")
        self.past = copy.deepcopy(self.initial)  # 含便签部分
        if os.environ.get("R5C_RELEARN") == "move":
            self.agent.relearn_moving()
            print("走位习惯已重置", flush=True)
        self.agent.strict = self.past.strict = True  # 起点模型保持原样，作对照
        self.pool = [copy.deepcopy(self.initial.state_dict())]
        self.everyone = Fast(self.agent, COUNT)
        self.team = {"new": Fast(self.agent, EACH), "first": Fast(self.initial, EACH), "past": Fast(self.past, EACH)}
        self.tally = {k: deque(maxlen=40) for k in ("first", "past", "script")}
        self.drilling, self.versus, self.still = False, 0.0, False

    def assess(self, old, now):
        board = None
        if TALK and (self.facts[now, :, 0] > 0).any():  # 暗号重新算一遍，梯度才能传给写的人
            who = self.writers[now]
            have = who >= 0
            slots = torch.zeros((*who.shape, SLOT), device="cuda")
            if have.any():
                slots = slots.index_put(have.nonzero(as_tuple=True), self.write(self.agent, who[have]))
            board = self.facts[now], slots
        pair = torch.stack((self.bank[old], self.bank[now]), 1)
        heads, _ = self.agent(pair, self.sounds[now], self.zooms[now], self.memories[now], self.allowed[now], board, self.places[now] if (self.places[now, 0] > 0).any() else None)
        return heads, self.judge(self.states[now])[:, 0]

    def write(self, agent, at):
        """第 at 帧画面的主人写下的暗号。"""
        grid = self.bank[at].float()
        with torch.no_grad():
            token = grid.flatten(1, 2)[torch.arange(len(grid), device="cuda"), agent.heat(grid).argmax(1)]
        return agent.talk.write(token, self.facts[at])

    def notes(self, now):
        return (self.facts[now].clone(), self.slots[now].clone()) if TALK else ()

    @torch.no_grad()
    def travel(self, kind, mine, at, out, rows, yaws, sees):
        """整图里眼前没有敌人时，把怎么走的修正加到动作打分上。"""
        n, history = len(out), self.env.history
        self.bases[at : at + n] = torch.tensor(out[:, :-4], device="cuda", dtype=torch.float32)
        start, then = history[0][1], next((r for t, r in reversed(history) if t <= history[-1][0] - SPAN), history[0][1])
        where = [place(r, start[i], then[i], yaws[i], not sees[i] and not r["out"], r["time"] - start[i]["time"]) for i, r in enumerate(rows)]
        self.places[at : at + n] = torch.tensor(where, device="cuda", dtype=torch.float32)
        for s in (0, 1):
            part = slice(s * EACH, (s + 1) * EACH)
            agent = self.agent if s == mine or kind in ("self", "script") else self.initial if kind == "first" else self.past
            out[part, :-4] += agent.trail(self.places[at + part.start : at + part.stop]).cpu().numpy()
        return out

    def follow(self):
        """跟老师学走路：只改走路那部分，不碰瞄准和开火。返回各动作头与老师一致的比例（学之前测）。"""
        if not self.walks:
            return None
        at, before, goal = (torch.cat(x) for x in zip(*self.walks))
        sizes, rate = base.HEADS, None
        for step in range(300):
            ids = torch.randint(len(at), (1024,), device="cuda") if step else torch.arange(len(at) - len(self.walks[-1][0]), len(at), device="cuda")
            parts = (before[ids] + self.agent.trail(at[ids])).split(sizes, 1)
            if not step:
                rate = [round((p.argmax(1) == goal[ids, k]).float().mean().item(), 2) for k, p in enumerate(parts)]
                continue
            loss = sum(nn.functional.cross_entropy(p, goal[ids, k]) for k, p in enumerate(parts))
            self.walker.zero_grad(set_to_none=True)
            loss.backward()
            self.walker.step()
        return rate

    @torch.no_grad()
    def consult(self, kind, mine, at, out, k):
        """把队友便签的影响加到动作打分上，并在该改写的时候改写自己的便签。"""
        n, board, rows = len(out), self.board, self.env.history[-1][1]
        self.facts[at : at + n] = torch.tensor(board["facts"], device="cuda", dtype=torch.float32)
        self.slots[at : at + n], self.writers[at : at + n] = 0, -1
        for i, mates in enumerate(board["mates"]):
            for m, j in enumerate(mates[:MATES]):
                if board["by"][j] >= 0:
                    self.slots[at + i, m], self.writers[at + i, m] = board["slot"][j], board["by"][j]
        sight = torch.tensor(out[:, -3:-2], device="cuda", dtype=torch.float32)
        for s in (0, 1):
            part = slice(at + s * EACH, at + (s + 1) * EACH)
            agent = self.agent if s == mine or kind in ("self", "script") else self.initial if kind == "first" else self.past
            out[s * EACH : (s + 1) * EACH, :-4] += agent.talk.read(self.facts[part], self.slots[part], sight[s * EACH : (s + 1) * EACH]).cpu().numpy()
            if k % round(EVERY * HZ) == 0:
                for i, words in enumerate(self.write(agent, torch.arange(part.start, part.stop, device="cuda"))):
                    who = s * EACH + i
                    if rows[who]["out"]:  # 出局后不再改写，最后一张留着
                        continue
                    board["slot"][who], board["by"][who] = words, at + who
        return out

    def infer(self, kind, mine, old, at):
        """mine 为用当前策略的那一队；kind 是另一队的来历。"""
        get = lambda a, b: (self.bank[old + a : old + b], self.bank[at + a : at + b], self.sounds[at + a : at + b], self.zooms[at + a : at + b], self.memories[at + a : at + b])
        if kind in ("self", "script"):
            return self.everyone(*get(0, COUNT))
        # 各 Fast 的输出缓冲是独立的，可以先后运行再拼接。
        return torch.cat([self.team["new" if s == mine else kind](*get(s * EACH, (s + 1) * EACH)) for s in (0, 1)])

    def begin(self, kind):
        """摆好一回合，返回两队距离。"""
        gap = float(self.rng.uniform(*GAP))
        self.env.reset(gap, TURN)
        return gap

    sway = False  # 这回合的走位由程序安排

    def swing(self, last):
        """横移：多半保持方向，偶尔换向，夹杂跳和蹲。"""
        way = SIDE.get(int(last), 0) ^ int(self.rng.random() < 0.4)
        return SWAY[way + 2 * int(self.rng.choice(3, p=(0.7, 0.15, 0.15)))]

    hip = [False] * COUNT  # 谁的枪不需要开镜

    def assist(self, k, rows, sight, living, sent):
        """发出动作前的最后一步，可直接改 sent。返回每人的扳机和开镜是否被别的动作占用。"""
        return [False] * COUNT

    def extra(self, old, new):
        """每人额外的即时奖励。"""
        return 0.0

    @torch.no_grad()
    def play(self, kind="self", first=0):
        """打一回合，画面特征写入 bank[first:]。返回可用于训练的轨迹和统计。"""
        env, n = self.env, COUNT
        mine = self.round % 2
        learn = [i for i in range(n) if kind == "self" or side(i, n) == mine]
        gap = self.begin(kind)
        minds = [Memory() for _ in range(n)]
        leads, self.lead = [Lead() for _ in range(n)], LEAD if os.environ.get("R5C_LEAD_AB") != "1" or self.round // 2 % 2 else 0.0
        seen, used, k = [False] * n, 1, 0
        held = np.zeros((n, 6), int)
        heard = np.zeros((n, HEARD, 2 * BANDS), np.float32)
        board = self.board = dict(pings=Board(n), slot=[None] * n, by=[-1] * n)
        muted = int(self.rng.integers(2)) if TALK and kind == "self" and self.rng.random() < MUTE else None
        swing = False  # 这一帧是否由程序新选了走位
        tracks = [dict(teach=[], now=[], old=[], act=[], mask=[], logp=[], reward=[], note=[]) for _ in range(n)]
        loop, age, last, stale, parts = [], [], time.monotonic(), 0, []
        neutral = np.array(IDLE)
        while first + n * (k + 1) <= CAPACITY:
            marks = [time.monotonic()]
            images, stamps, views, zooms, _, repeated = env.observe()
            marks.append(time.monotonic())
            sounds = env.listen()
            heard = np.concatenate((heard[:, sounds.shape[1] :], sounds), 1)
            stale += sum(repeated)
            done = env.over.is_set()
            fresh = env.history[used - 1 :]
            used += len(fresh) - 1
            rows = fresh[-1][1]
            if k:
                gained = np.zeros(n)
                for (_, a), (_, b) in zip(fresh, fresh[1:]):
                    gained += np.array(outcome(a, b, seen)) + self.extra(a, b)
                for t, g, alive in zip(tracks, gained, living):  # 出局后的收益不再计入
                    if alive:
                        t["reward"].append(float(g))
            if done:
                break
            living = [not r["out"] and not r.get("rest") for r in rows]
            at, old = first + n * k, first + n * max(0, k - BACK)
            self.bank[at : at + n].copy_(self.encoder.encode_pair(images))
            marks.append(time.monotonic())
            self.sounds[at : at + n] = torch.from_numpy(heard).cuda()
            self.zooms[at : at + n] = torch.tensor(zooms, device="cuda", dtype=torch.float32)
            yaws = [view[1] - aim[1] for view, aim in zip(views, zooms)]
            if self.lead:  # 当作“少转了这么多”，瞄准和开火时机都按提前后的位置算
                self.zooms[at : at + n, 1] -= torch.tensor([x.rate() * self.lead for x in leads], device="cuda", dtype=torch.float32)
            self.memories[at : at + n] = torch.tensor([m.recall(y) for m, y in zip(minds, yaws)], device="cuda", dtype=torch.float32)
            out = self.infer(kind, mine, old, at).float().cpu().numpy().astype(np.float64)
            self.places[at : at + n] = 0
            sees = out[:, -3] > 0.5
            if self.roam:  # 队友的位置一直显示在画面上：那个方向上的人不当敌人
                for i in range(n):
                    spot = views[i][1] - out[i, -2]
                    sees[i] &= not any(abs((math.degrees(math.atan2(rows[j]["pos"][1] - rows[i]["pos"][1], rows[j]["pos"][0] - rows[i]["pos"][0])) - spot + 180) % 360 - 180) < max(4.0, 1500 / max(1.0, math.dist(rows[i]["pos"], rows[j]["pos"]))) for j in group(rows, i, True) if j != i and not rows[j]["out"])
            if TALK:
                clock = time.monotonic()
                board["mates"] = [[] if side(i, n) == muted else [j for j in group(rows, i, True) if j != i] for i in range(n)]
                board["facts"] = [board["pings"].read(i, board["mates"][i], rows, yaws[i], clock) for i in range(n)]
                if any(board["mates"]):
                    out = self.consult(kind, mine, at, out, k)
                else:
                    self.facts[at : at + n], self.slots[at : at + n], self.writers[at : at + n] = 0, 0, -1
            if self.roam:
                out = self.travel(kind, mine, at, out, rows, yaws, sees)
            marks.append(time.monotonic())
            out, (_, sight, yaw, stage) = out[:, :-4], out[:, -4:].T
            allowed = np.array([[True] * len(SEEK) if self.roam and not s else m.allowed(s) for m, s in zip(minds, sees)])
            self.allowed[at : at + n] = torch.from_numpy(allowed).cuda()
            out[:, -len(SEEK) :][~allowed] = -1e9
            acts, logps = draw(self.rng, out)
            mask = np.array(masks(k))
            held = np.where(mask, acts, held)
            if self.still:
                held[:, 0], mask[0] = 0, False
            elif self.sway:
                if mask[0]:
                    held[:, 0] = [self.swing(x) for x in held[:, 0]] if k else self.rng.choice(SWAY[:2], n)
                swing = bool(mask[0])
                mask[0] = False
            held[sees, 5] = 0
            held[self.hip, 4] = 0
            sent = np.where(np.array(living)[:, None], held, neutral)
            busy = self.assist(k, rows, np.where(sees, sight, 0) if self.roam else sight, living, sent)
            env.act(sent.tolist(), k, stage == 2)
            if kind == "script":
                env.script([i for i in range(n) if i not in learn])
            for i, mind in enumerate(minds):
                leads[i].note(sees[i], stamps[i], views[i][1], yaw[i])
                if TALK and sees[i] and living[i]:
                    board["pings"].spot(i, rows, [j for j in group(rows, i, False) if not rows[j]["out"]], views[i][1] - yaw[i], time.monotonic())
                mind.note(sees[i], views[i][1], yaw[i], yaws[i], SEEK[held[i, 5]] if mask[5] else 0)
            now = time.monotonic()
            parts.append(np.diff([*marks, now]) * 1000)
            loop.append((now - last) * 1000)
            age.append((now - min(stamps)) * 1000)
            last = now
            for i, t in enumerate(tracks):
                if not living[i]:
                    continue
                t["now"].append(at + i)
                t["old"].append(old + i)
                t["act"].append(held[i].copy())
                t["teach"].append(int(held[i, 0]) if swing and sees[i] else -1)  # 看得见对手时跟着程序学走位
                heads = mask & np.array((True, held[i, 5] == 0, True, not busy[i], not busy[i] and not self.hip[i], True))
                t["mask"].append(heads)
                t["logp"].append(float((logps[i] * heads).sum()))
                t["note"].append((stamps[i], views[i], zooms[i], float(sight[i])))
            k += 1
        env.finish()
        history, times = env.history, [h[0] for h in env.history]
        final, closing = history[-1][1], ending(history[-1][1])
        for t, r, alive in zip(tracks, closing, living):
            if len(t["reward"]) < len(t["now"]):
                t["reward"].append(0.0)
            t["reward"][-1] += r
        confused = self.judge_round(tracks, history, times)
        self.round += 1
        best = winner(final)
        if kind != "self":
            dealt = [sum(r["dealt"] for r in final[s * EACH : (s + 1) * EACH]) for s in (0, 1)]
            for i in sorted({r.get("lane"): i for i, r in enumerate(final) if side(i, n) == mine}.values()):  # 每块场地一个结果
                self.tally[kind].append((WON[settled(final, i)], dealt[mine], dealt[1 - mine]))
        pct = lambda x: [round(float(v), 1) for v in np.percentile(x[1:] or [0], [50, 95])]
        metrics = dict(
            round=self.round, kind=kind, lead=round(self.lead, 3), sway=self.sway, mine=mine, winner=best, left=left(final), seconds=round(final[0]["time"] - env.start, 1), frames=k,
            gap=round(gap), dealt=[round(r["dealt"]) for r in final], downs=[r["downs"] for r in final],
            faced=round(float(np.mean([s is True for s in seen])), 2), muted=muted, confused=confused, doubt=self.doubt,  # doubt：把握度门槛 → [漏看, 误认]
           
            visible=round(float(np.mean([bool(r["see"]) for _, h in history for r in h if not r["out"]])), 2),
            ads=round(float(np.mean([a[4] for t in tracks for a in t["act"]])), 2),
            returns=[round(sum(t["reward"]), 1) for t in tracks], flips=round(float(np.mean([t["flips"] for t in tracks])), 1),
            fire_deg=[round(float(np.median(t["off"])), 1) if len(t["off"]) >= 5 else None for t in tracks],  # 开火时准星离人多少度
            fire_high=[round(float(np.median(t["high"])), 1) if len(t["high"]) >= 5 else None for t in tracks],  # 其中偏高多少度
            miss=[round(float(np.mean(t["miss"])), 2) if len(t["miss"]) >= 5 else None for t in tracks],  # 开火时偏出身体多远，1 为 150 单位以上
            switches=round(float(np.mean([np.abs(np.diff([a[4] for a in t["act"]])).mean() * HZ for t in tracks if len(t["act"]) > 1] or [0])), 2),  # 每秒开关镜几次
            loop_ms=pct(loop), parts_ms=np.median(parts, 0).round(1).tolist(),  # 取画面（含等待）、声音和上传、推理、其余
            photon_to_action_ms=pct(age), stale=round(stale / (n * k), 2),
        )  # fmt: skip
        with (RUN / "rounds.jsonl").open("a") as f:
            f.write(json.dumps(dict(metrics=metrics, history=history)) + "\n")
        return [tracks[i] for i in learn if tracks[i]["now"]], metrics

    def judge_round(self, tracks, history, times):
        """回合后补上监督、全局状态和价值。返回 [只有队友在画面里时误认成敌人的比例, 敌人在时漏看的比例, 画面里没人却以为看见敌人的比例]。"""
        alone, missed, ghosts = [], [], []
        ready = self.env.recoil(times[-1])
        spots_of = self.places.cpu().numpy() if self.roam else None
        for i, t in enumerate(tracks):
            act = np.array(t["act"]).reshape(-1, 6)
            turn = np.stack([np.array(TURNS[h])[act[:, h + 1]] for h in (0, 1)], 1)
            turn[act[:, 5] > 0, 0] = 0
            t["reward"] = list(np.array(t["reward"]) - SHAKE * np.abs(np.diff(turn, axis=0, prepend=turn[:1])).sum(1))
            way = np.sign(turn[:, 0])
            t["flips"] = float((way[1:] * way[:-1] < 0).mean() * HZ) if len(way) > 1 else 0.0
            t["label"], t["bearing"], t["goods"], t["off"], t["high"], t["hurt"], t["miss"], views = [], [], [], [], [], [], [], []
            t["reward"] = list(np.array(t["reward"]) - SWITCH * np.abs(np.diff(act[:, 4], prepend=act[:1, 4])))
            walks = []
            for n, ((stamp, view, (zoom, ahead, owed), saw), chosen) in enumerate(zip(t.pop("note"), act)):
                focal = FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom)
                if ready:  # 后坐力抬高的是镜头，服务端的视角里没有
                    view = tuple(a + b for a, b in zip(view, self.env.kick(i, stamp)))
                best, spots, mates, toward = aims(history, times, stamp, i, view, focal, SCALE)
                if best[2] and chosen[3] == 1:
                    t["off"].append(math.degrees(math.atan(math.hypot(*best[:2]) / focal)))
                    t["high"].append(high := math.degrees(math.atan(best[1] / focal)))
                    if best[3] != 2:  # 弹匣空了按着扳机不算
                        t["miss"].append(astray(*best[:2], focal, 300 * 2 ** toward[2]))
                        t["reward"][n] -= MISS / HZ * t["miss"][-1]
                    if (need := high - owed) > 0.3:
                        t["reward"][n] += PULL * min(turn[n, 1] * turn_scale(zoom), need)
                t["label"].append((*best, *spots))
                t["bearing"].append(toward)
                t["hurt"].append(struck(history, times, stamp, i))
                rows = moment(history, times, stamp)
                if self.roam and spots_of[t["now"][n]][0] and (do := lesson(rows[i], (view[0] + owed, view[1] - ahead), spots_of[t["now"][n]][11] > 0, ACTIONS[0], TURNS, SEEK)):
                    walks.append((t["now"][n], do))
                t["goods"].append((0.0, 0.0, 0.0, 2, 0.0, 2 + (rows[i]["clip"] > 0)))
                views.append(overview(rows, i, self.env.start))
                if best[2]:
                    missed.append(saw)
                elif mates:
                    alone.append(saw > 0.5)
                else:
                    ghosts.append(saw)
            if walks:
                at = torch.tensor([w[0] for w in walks], device="cuda")
                self.walks.append((self.places[at].clone(), self.bases[at].clone(), torch.tensor([w[1] for w in walks], device="cuda")))
            if views:
                states = torch.tensor(views, device="cuda", dtype=torch.float32)
                self.states[torch.tensor(t["now"], device="cuda")] = states
                t["value"] = self.judge(states)[:, 0].tolist()
        self.doubt = {str(c): [round(float(np.mean(x)), 2) if len(x) >= 10 else None for x in (np.array(missed) <= c, np.array(ghosts) > c)] for c in (0.5, 0.7, 0.8, 0.9)}
        return [round(float(np.mean(alone)), 2) if len(alone) >= 10 else None, *self.doubt["0.5"]]

    @torch.no_grad()
    def aim_error(self, now, labels):
        """定位结果离最近的可见敌人多少度（中位数，按各帧的开镜倍数换算），训练该批之前测。"""
        ids = (labels[:, 2] > 0).nonzero()[:, 0]
        if len(ids) < 10:
            return None
        ids = ids[torch.randperm(len(ids), device="cuda")[:512]]
        focal = FOCAL * (1 + (ZOOM_FOCAL - 1) * self.zooms[now[ids], :1])
        right, down, _ = self.agent.eyes.localizer.refine(self.agent.heat(self.bank[now[ids]].float()), focal)
        x = focal * torch.deg2rad(right).tan()
        xy = torch.cat((x, torch.sqrt(focal**2 + x.square()) * torch.deg2rad(down).tan()), 1)
        foes = labels[ids, 4:13].reshape(-1, 3, 3)
        gap = (foes[..., :2] - xy[:, None]).norm(dim=-1) + 1e6 * (foes[..., 2] == 0)
        return round(torch.rad2deg(torch.atan(gap.amin(1) / focal[:, 0])).median().item(), 2)

    def update(self, tracks):
        row = super().update(tracks)
        row["hit_side"] = self.hit_side
        row["follow"] = self.follow()  # 与走路老师一致的比例：移动、水平、垂直、扳机、开镜、大转身
        row["gpu_gb"] = [round(f() / 2**30, 1) for f in (torch.cuda.memory_allocated, torch.cuda.memory_reserved)]  # 实际在用、向显卡占着的
        torch.cuda.empty_cache()  # 每批大小不同，碎片会越攒越多
        row["stage"] = f"{EACH}v{EACH}"
        for name in ("turn", "level", "stash", "items"):
            row.pop(name)
        torch.save(self.judge.state_dict(), RUN / "judge.pt")
        if self.updates % KEEP_EVERY == 0:
            self.pool = [*self.pool, {k: v.clone() for k, v in self.agent.state_dict().items()}][-8:]
            torch.save(self.agent.state_dict(), RUN / f"step{self.steps}.pt")
        for name, games in self.tally.items():
            if games:
                wins = Counter(g[0] for g in games)
                row[f"vs_{name}"] = f"{wins[1]}胜{wins[0]}负{wins[None]}平 伤害{np.mean([g[1] for g in games]):.0f}比{np.mean([g[2] for g in games]):.0f}"
        return row

    def choose(self):
        x = self.rng.random()
        if x < SCRIPT:
            return "script"
        if x < SCRIPT + PAST:
            self.past.load_state_dict(self.pool[self.rng.integers(len(self.pool))])
            return "past"
        return "self"

    def fit(self):
        # 更新前先各测几回合，作为起点。
        opening = ["first", "script"] * 2
        while self.steps < TOTAL:
            tracks, frames = [], 0
            while frames < BATCH and frames + LONGEST < CAPACITY:
                kind = opening.pop() if opening else "first" if self.round % 12 == 0 else self.choose()
                got, metrics = self.play(kind, frames)
                tracks += got
                frames += COUNT * metrics["frames"]
                self.steps += sum(len(t["now"]) for t in got)
                print("round", json.dumps(metrics), flush=True)
            began = time.monotonic()
            row = self.update(tracks)
            row["update_s"] = round(time.monotonic() - began, 1)
            with (RUN / "updates.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[jb] progress {self.steps}/{TOTAL} {row}", flush=True)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("CUDA", torch.cuda.get_device_name(0), "run", RUN, f"{EACH}v{EACH} {HZ} Hz", flush=True)
    encoder = Encoder()
    encoder.encode_pair([np.zeros((HEIGHT, WIDTH, 3), np.uint8)] * COUNT)
    RUN.mkdir(parents=True)
    SquadTrainer(connect((WIDTH, HEIGHT), EACH), encoder).fit()


if __name__ == "__main__":
    main()
