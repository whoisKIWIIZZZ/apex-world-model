"""60 Hz 双人自博弈：每帧画面一次策略推理，双方共用一份策略，各看自己的画面。

与 duel_train.py 的区别：
- 决策不等服务端，转动每帧都选；移动、扳机、开镜分别每 MOVE_HOLD、KEY_HOLD、AIM_HOLD 帧才重新选，
  其余帧沿用上次的选择，且不计入该动作头的概率。逐帧随机切换方向等于原地不动。
- 输入还有双声道声音；另有开镜动作头，瞄准换算随开镜程度变化。
- 特征留在显存，PPO 更新直接按下标取，不经过内存拷贝。
"""

import copy
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from actions import AGILE
from duel_task import STEADY, ACTIONS, ending, facing, goods, label, looted, outcome, winner
from vision import DEGREES, ZOOM_FOCAL, FOCAL, GRID, GUIDANCE, HEIGHT, SCALE, WIDTH, Encoder, MotionGrid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linux"))
from realtime_env import BANDS, HZ, MOVE_HOLD, SEEK, SEEK_HOLD, connect, frame_state  # noqa: E402
from duel_scene import HEALTH, SHIELD, SITES  # noqa: E402
from seek import Memory  # noqa: E402
from lessons import LESSONS, Course, score  # noqa: E402

TOTAL = int(os.environ.get("R5C_TOTAL", 1_000_000))
RUN = Path("runs") / time.strftime("rt-%Y%m%d-%H%M%S")
ACTED = [*(len(h) for h in ACTIONS), 2]  # 最后一个：是否开镜
HEADS = [*ACTED, len(SEEK)]  # 大转身由单独的网络给出
MEMORY = 5
DRILL_SHARE = 0.25  # 进入蓝箱阶段后仍保留的转身练习比例
ALIGN = float(os.environ.get("R5C_ALIGN", 0))  # 准星离人多少像素以内才倾向开火（高斯宽度）；0 为看见就开火
REPLAY = int(os.environ.get("R5C_REPLAY", 1000))  # 每批最多留多少帧供识别部分反复练；每帧约 2 MB 显存，共留 14 批
KEY_HOLD, AIM_HOLD = -(-3 * HZ // 60), int(os.environ.get("R5C_AIM_HOLD", 12)) * HZ // 60
HEARD = 30  # 听最近 30 步（0.5 秒）
BACK = -(-3 * HZ // 60)  # 60 Hz 时 运动特征与 3 帧（50 ms）前的画面比较
CAPACITY = int(os.environ.get("R5C_CAPACITY", 7000))  # 一批最多保存的画面数，约 14 GB 显存
BATCH_FRAMES = 4000
# 抖动惩罚：相邻两帧所选转动每相差 1° 扣这么多；转动头的探索奖励也调低。
RIVAL = os.environ.get("R5C_RIVAL") == "1"  # 对手是真人：只用策略一方（下标 0）的轨迹训练
TEACH = float(os.environ.get("R5C_TEACH", 0.5))  # 模仿程序走位的权重
SHAKE = float(os.environ.get("R5C_SHAKE", 0.006))
ENTROPY = (float(os.environ.get("R5C_MOVE_ENTROPY", 0.008)), 0.002, 0.002, 0.008, 0.008, 0.008)
TURNS = [[c * DEGREES for c in h] for h in ACTIONS[1:3]]
LONGEST = 2600  # 一回合最多的画面数（捡枪任务 20 秒）
LOOT_SHARE = float(os.environ.get("R5C_LOOT", 0))  # 空手出生、自己捡枪和子弹的回合比例
SPRINT = ACTIONS[0].index(("forward", "sprint"))
GAMMA, LAMBDA = 0.999, 0.993
LIFE = HEALTH + SHIELD


class Ears(nn.Module):
    """0.5 秒双声道频谱 → 64 维特征；附带训练时监督的方位和距离估计。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2 * BANDS, 64, 5, stride=2), nn.GELU(),
            nn.Conv1d(64, 64, 5, stride=2), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * 5, 64), nn.Tanh(),
        )  # fmt: skip
        self.where = nn.Linear(64, 3)  # 右、前（单位向量）、距离

    def forward(self, sound):
        return self.net(sound.transpose(1, 2))


class Hits(nn.Module):
    """被打中时准星周围的红色箭头指向对手：看画面中央偏下一块，给出（中枪的概率，右、前）。"""

    def __init__(self):
        super().__init__()
        h, w, c = GRID
        self.rows, self.cols = slice(h // 3, h * 5 // 6), slice(w // 4, w * 3 // 4)
        cells = len(range(h)[self.rows]) * len(range(w)[self.cols])
        self.token = nn.Linear(c, 12)
        self.net = nn.Sequential(nn.GELU(), nn.Flatten(), nn.Linear(12 * cells, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, grid):
        """(N, 3)：中枪的 logit、右、前。"""
        return self.net(self.token(grid[:, self.rows, self.cols].flatten(1, 2)))

    def told(self, grid):
        hit, way = self(grid).split((1, 2), 1)
        hit = hit.sigmoid()
        return torch.cat((hit, hit * way), 1)

    def loss(self, grid, hurt, toward):
        """hurt：1 刚中枪、0 没有、-1 说不准（不教）。toward：对手方位（右、前、距离）。"""
        out, known, hit = self(grid), (hurt >= 0).float(), (hurt > 0).float()
        share = ((hit * known).sum() / known.sum().clamp(min=1)).clamp(0.02, 0.98)
        weight = known * torch.where(hit > 0, 0.5 / share, 0.5 / (1 - share))
        loss = (nn.functional.binary_cross_entropy_with_logits(out[:, 0], hit, reduction="none") * weight).mean()
        return loss + ((out[:, 1:] - toward[:, :2]).square().sum(1) * hit).sum() / hit.sum().clamp(min=1)


class Items(nn.Module):
    """看右下角弹药栏判断缺枪 0、缺子弹 1、该换弹 2、能打 3，以及该捡的东西在画面哪里。

    弹匣和备弹的数字各只有一两个 patch，所以保留每格的位置，不做平均。
    """

    def __init__(self):
        super().__init__()
        c = GRID[2]
        self.heat = nn.Sequential(nn.Linear(c, 96), nn.GELU(), nn.Linear(96, 2))  # 枪、子弹
        self.sight = nn.Sequential(nn.Linear(c, 32), nn.GELU(), nn.Linear(32, 2))
        self.row, self.col = GRID[0] * 5 // 6, GRID[1] * 3 // 4
        cells = (GRID[0] - self.row) * (GRID[1] - self.col)
        self.digits = nn.Linear(c, 24)
        self.hud = nn.Sequential(nn.GELU(), nn.Linear(24 * cells, 64), nn.GELU(), nn.Linear(64, 4))
        # 推理要捕获成 CUDA 图，期间不能从内存搬常量，所以先放在显存里。
        self.register_buffer("stages", torch.arange(3), persistent=False)
        self.register_buffer("press", torch.tensor(((0.0, -6.0, -6.0, -4.0),) * 2 + ((-6.0, -6.0, 0.0, -4.0),) * 2), persistent=False)
        with torch.no_grad():  # 学会之前当作能打，不影响原来的策略
            self.hud[-1].weight.mul_(0.1)
            self.hud[-1].bias.copy_(torch.tensor((0.0, 0.0, 0.0, 3.0)))

    def status(self, grid):
        return self.hud(self.digits(grid[:, self.row :, self.col :]).flatten(1))

    def find(self, grid, kind):
        """第 kind 种东西的热图 (N, P) 和峰值处“看得见”的 logit。"""
        rows = torch.arange(len(grid), device=grid.device)
        tokens = grid.flatten(1, 2)
        heat = self.heat(tokens)[rows, :, kind]
        return heat, self.sight(tokens[rows, heat.argmax(1)])[rows, kind, None]

    def loss(self, grid, truth):
        """truth：u、v、看得见、阶段、方位、弹药栏类别。"""
        stage, hud = truth[:, 3].long(), truth[:, 5].long()
        # 缺子弹、该换弹都只占很短时间，各类按出现次数平衡。
        rare = 1 / hud.bincount(minlength=4).clamp(min=4)[hud]
        loss = (nn.functional.cross_entropy(self.status(grid), hud, reduction="none") * rare).sum() / rare.sum()
        rows = (stage < 2).nonzero()[:, 0]
        if len(rows):
            heat, sight = self.find(grid[rows], stage[rows])
            goal, shown = truth[rows, :2], truth[rows, 2]
            near = (-(self.centers - goal[:, None]).square().sum(-1) / (2 * 8.0**2)).softmax(-1)
            loss = loss + (nn.functional.cross_entropy(heat, near, reduction="none") * shown).mean()
            loss = loss + nn.functional.binary_cross_entropy_with_logits(sight[:, 0], shown)
        return loss


class Agent(nn.Module):
    strict = False  # 开火和瞄准都只听“峰值处是不是敌人”的判断；多人局用，见 squad_train.py

    def __init__(self):
        super().__init__()
        space = gym.spaces.Box(-np.inf, np.inf, (2, *GRID), np.float32)
        self.eyes = MotionGrid(space)
        self.ears = Ears()
        # 顺序：运动、视觉引导（与旧存档一致），然后开镜偏好、开镜程度、听觉。
        # 最后五项与捡装备有关：三个阶段、该捡的东西是否看得见、它在多右边。
        size = self.eyes.features_dim + 2 + 64 + 3 + 5
        self.items = Items()
        self.items.register_buffer("centers", self.eyes.localizer.centers.clone(), persistent=False)
        self.actor = nn.Linear(size, sum(ACTED))
        # 对手是否在画面里：只看热图峰值处的特征。
        self.sight = nn.Sequential(nn.Linear(GRID[2], 32), nn.GELU(), nn.Linear(32, 1))
        # 往哪边大转身：声音、记忆、是否看得见。
        self.hits = Hits()
        self.seek = nn.Sequential(nn.Linear(64 + 3 + MEMORY + 1 + 3 + 3, 64), nn.Tanh(), nn.Linear(64, len(SEEK)))
        self.critic = nn.Sequential(nn.Linear(size, 128), nn.Tanh(), nn.Linear(128, 1))
        with torch.no_grad():
            nn.init.orthogonal_(self.actor.weight, 0.01)
            self.actor.bias.zero_()
            # 视觉头给出瞄准和扳机的初始偏好，移动由 PPO 探索。
            seen = self.eyes.features_dim
            self.actor.weight[-GUIDANCE - 2 : -2, seen - GUIDANCE : seen].copy_(torch.eye(GUIDANCE))
            self.actor.bias[-4] = -2.0
            self.actor.weight[-1, seen] = 1.0
            self.seek[-1].weight.mul_(0.1)
            self.seek[-1].bias.zero_()[0] = 1.0
        self.prime()

    @torch.no_grad()
    def prime(self):
        """看得见要捡的东西时，初始偏好是冲过去。"""
        self.actor.weight[SPRINT, -2] = 4.0

    @torch.no_grad()
    def relearn_turning(self):
        """忘掉准星和移动的旧习惯，回到“跟着视觉引导走”。换灵敏度后旧习惯是错的。"""
        moves, turns = len(ACTIONS[0]), len(ACTIONS[1]) + len(ACTIONS[2])
        seen = self.eyes.features_dim
        rows = slice(0, moves + turns)
        nn.init.orthogonal_(self.actor.weight[rows], 0.01)
        self.actor.bias[rows] = 0
        self.actor.weight[moves : moves + turns, seen - GUIDANCE : seen - GUIDANCE + turns] = torch.eye(turns, device=self.actor.weight.device)
        self.prime()

    @torch.no_grad()
    def relearn_moving(self):
        """忘掉站位和走位的旧习惯，各种移动重新平均地试；瞄准、开火不变。"""
        rows = slice(0, len(ACTIONS[0]))
        nn.init.orthogonal_(self.actor.weight[rows], 0.01)
        self.actor.bias[rows] = 0
        self.prime()

    def look(self, grid, zoom):
        """(看得见的概率的 logit, 水平方向)。"""
        focal = FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom)
        eyes = self.eyes.localizer
        heat = self.heat(grid)
        token = grid.flatten(1, 2)[torch.arange(len(grid), device=grid.device), heat.argmax(1)]
        return self.sight(token), eyes.refine(heat, focal)[0]

    def heat(self, grid):
        """对手热图。多人局里稍微偏向画面中心，几个敌人同样明显时先打离准星近的。"""
        head = self.eyes.localizer
        heat = head.heatmap(grid).flatten(1)
        return heat - head.centers.norm(dim=1) / (30 * SCALE) if self.strict else heat

    def evaluate(self, pairs, sound, aim, memory):
        """全部动作头的 logits、价值、看得见目标的概率、目标水平方向（度）、阶段。

        目标是对手；自己判断缺枪或缺子弹时，目标换成要捡的东西，准星、大转身都跟着换。

        aim：每幅画面的开镜程度、未显示的右转和下转（度）；memory 见 Memory。
        """
        pairs = pairs.float()
        zoom = aim[:, :1]
        eyes = self.eyes(pairs, zoom, aim[:, 1:])
        with torch.no_grad():
            sight, yaw = self.look(pairs[:, 1], zoom)
            # 扳机网络的“开火”类已经训练过，与新的可见判断取大者。
            grid = pairs[:, 1]
            if self.strict:
                sight = sight.sigmoid()
                head = self.eyes.localizer
                focal = FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom)
                right, down, _ = head.refine(self.heat(grid), focal)
                shoot = sight
                if ALIGN:  # 准星离人越远越不该开火；扣掉已发出、画面还没反映的转动
                    off = torch.cat((right - aim[:, 1:2], down - aim[:, 2:]), 1).norm(dim=1, keepdim=True)
                    shoot = sight * torch.exp(-0.5 * (torch.deg2rad(off) * focal / ALIGN).square())
                fire = torch.cat((1 - shoot, shoot), 1).clamp(min=0.0025).log()
                eyes = torch.cat((eyes[:, :-GUIDANCE], head.steer(right, down, sight, zoom, aim[:, 1:]), fire, eyes[:, -2:]), 1)
            else:
                sight = torch.maximum(sight.sigmoid(), eyes[:, -3:-2].exp())
            hud = self.items.status(grid).argmax(1)
            stage = hud.clamp(max=2)
            lacking = (stage < 2)[:, None]
            heat, found = self.items.find(grid, stage.clamp(max=1))
            found = found.sigmoid()
            right, down, _ = self.eyes.localizer.refine(heat, FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom))
            steer = self.eyes.localizer.steer(right, down, (found > 0.5).float(), zoom, aim[:, 1:])
            # 缺东西时准星朝物品；弹匣空了就按换弹；其余用原来的引导。
            turning = torch.where(lacking, steer, eyes[:, -GUIDANCE:-4])
            press = torch.where((hud < 3)[:, None], self.items.press[hud], eyes[:, -4:])
            eyes = torch.cat((eyes[:, :-GUIDANCE], turning, press), 1)
            sight, yaw = torch.where(lacking, found, sight), torch.where(lacking, right, yaw)
            phase = (stage[:, None] == self.items.stages).to(sight.dtype)
            want = torch.cat((phase, lacking * found, lacking * found * right / 45), 1)
        # 扳机偏好里“开火”比“看不到人”高多少，就多倾向开镜。
        ready = (eyes[:, -3:-2] - eyes[:, -4:-3]).clamp(-3, 3)
        ears = self.ears(sound)
        where = self.ears.where(ears).detach()
        x = torch.cat((eyes, ready, zoom.clamp(max=1), ears, where, want), 1)
        seek = self.seek(torch.cat((ears, where, memory, sight, phase, self.hits.told(pairs[:, 1]).detach()), 1))
        return torch.cat((self.actor(x), seek), 1), self.critic(x), sight, yaw, stage[:, None].to(sight.dtype)

    def restore(self, path):
        """载入存档；动作头或输入比存档多时，多出的部分保持初始值。"""
        own, saved = self.state_dict(), torch.load(path, weights_only=True, map_location="cuda")
        for name, value in saved.items():
            if name not in own:
                print("存档里的", name, "已不再使用", flush=True)
                continue
            if name.startswith("actor.") and len(own[name]) - len(value) == len(AGILE):  # 旧存档没有身法动作：插在移动头末尾，几乎不选
                at = len(ACTIONS[0]) - len(AGILE)
                fresh = torch.zeros((len(AGILE), *value.shape[1:]), device=value.device) - (12 if name == "actor.bias" else 0)
                value = torch.cat((value[:at], fresh, value[at:]))
            part = own[name][tuple(slice(n) for n in value.shape)]
            if part.shape != value.shape:
                raise ValueError(f"存档与网络不符：{name}")
            if name in ("actor.weight", "critic.0.weight", "seek.0.weight"):
                own[name][: len(value)] = 0
            part.copy_(value)
        if "items.heat.0.weight" not in saved:
            self.prime()
        print("restored", path, "新增", sorted(own.keys() - saved.keys()), flush=True)

    def forward(self, pairs, sound, aim, memory, allowed, board=None, place=None):
        logits, value, sight, *_ = self.evaluate(pairs, sound, aim, memory)
        if board is not None:  # 队友的便签
            logits = logits + self.talk.read(*board, sight.detach())
        if place is not None:  # 整图里怎么走
            logits = logits + self.trail(place)
        acted, seek = logits.split([sum(ACTED), len(SEEK)], 1)
        logits = torch.cat((acted, seek.masked_fill(~allowed, -1e9)), 1)
        return [Categorical(logits=l) for l in logits.split(HEADS, 1)], value[:, 0]


class Fast:
    """策略推理的 CUDA 图：省去逐个算子的调度开销。权重原地更新，无需重新捕获。"""

    def __init__(self, agent, count):
        self.pairs = torch.zeros((count, 2, *GRID), dtype=torch.bfloat16, device="cuda")
        self.sound = torch.zeros((count, HEARD, 2 * BANDS), device="cuda")
        self.zoom = torch.zeros((count, 3), device="cuda")
        self.memory = torch.zeros((count, MEMORY), device="cuda")
        self.agent = agent
        with torch.no_grad():
            for _ in range(3):
                self.run()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.run()

    def run(self):
        return torch.cat(self.agent.evaluate(self.pairs, self.sound, self.zoom, self.memory), 1)

    def __call__(self, old, now, sound, zoom, memory):
        self.pairs[:, 0].copy_(old)
        self.pairs[:, 1].copy_(now)
        self.sound.copy_(sound)
        self.zoom.copy_(zoom)
        self.memory.copy_(memory)
        self.graph.replay()
        return self.output


def draw(rng, logits):
    """各动作头独立采样；返回动作和对数概率。"""
    act, logp, at = [], [], 0
    for size in HEADS:
        part = logits[:, at : at + size]
        part = part - np.logaddexp.reduce(part, axis=1, keepdims=True)
        pick = (part + rng.gumbel(size=part.shape)).argmax(1)
        act.append(pick)
        logp.append(part[np.arange(len(part)), pick])
        at += size
    return np.stack(act, 1), np.stack(logp, 1)


def masks(k):
    """第 k 帧哪些动作头重新选择：移动、水平、垂直、扳机、开镜、大转身。"""
    return (k % MOVE_HOLD == 0, True, True, k % KEY_HOLD == 0, k % AIM_HOLD == 0, k % SEEK_HOLD == 0)


def advantages(rewards, values):
    out, last = np.zeros(len(rewards), np.float32), 0.0
    for k in reversed(range(len(rewards))):
        after = values[k + 1] if k + 1 < len(values) else 0.0
        last = rewards[k] + GAMMA * after - values[k] + GAMMA * LAMBDA * last
        out[k] = last
    return out


class Trainer:
    def __init__(self, env, encoder):
        self.env, self.encoder = env, encoder
        self.agent = Agent().cuda()
        if os.environ.get("R5C_RESUME"):
            self.agent.restore(os.environ["R5C_RESUME"])
        if os.environ.get("R5C_RELEARN") == "1":
            self.agent.relearn_turning()
            print("准星和移动的习惯已重置", flush=True)
        # 新手教程：从第几课开始（0 起）；不设则按固定比例混合各类回合。
        self.course = Course(int(os.environ["R5C_COURSE"])) if "R5C_COURSE" in os.environ else None
        self.initial = copy.deepcopy(self.agent).eval()
        self.optimizer = torch.optim.Adam(self.agent.parameters(), float(os.environ.get("R5C_LR", 3e-4)), eps=1e-5)
        self.bank = torch.empty((CAPACITY, *GRID), dtype=torch.bfloat16, device="cuda")
        self.sounds = torch.zeros((CAPACITY, HEARD, 2 * BANDS), device="cuda")
        self.zooms = torch.zeros((CAPACITY, 3), device="cuda")
        self.memories = torch.zeros((CAPACITY, MEMORY), device="cuda")
        self.allowed = torch.ones((CAPACITY, len(SEEK)), dtype=torch.bool, device="cuda")
        self.both = Fast(self.agent, 2)
        self.single = [Fast(self.agent, 1), Fast(self.initial, 1)]
        self.rng = np.random.default_rng(42)
        self.replay, self.drills = deque(maxlen=6), 60  # 识别部分的回放批数、每次更新练多少步
        self.round = self.steps = self.evals = self.updates = 0
        self.scores = deque(maxlen=20)
        # 出生点难度：0 空地相对，1 箱子两端；评估始终用 1。
        # 按伤害较高一方打掉的血量比例升降：差一点击杀也算好，只打中一两枪才降。
        self.versus = 1.0  # 对打评估的隔箱程度
        self.level = float(os.environ.get("R5C_LEVEL", 0.5))
        # 先单练转身：空地出生，偏离对手的角度从约 60° 练到 120–180°。
        # 最难一档最近 40 回合（80 人次）有九成在 1 秒内面对对手，才进入蓝箱。
        self.drilling = os.environ.get("R5C_DRILL", "1") == "1"
        self.turn = float(os.environ.get("R5C_ANGLE", 60))
        self.faced = deque(maxlen=40)
        self.stash = float(os.environ.get("R5C_STASH", 0))  # 捡枪任务的难度：东西离得多远、多偏

    @torch.no_grad()
    def play(self, side=None, base=0):
        """打一回合；画面特征写入 bank[base:]，返回双方轨迹。

        side 不为 None 时只有该方用当前策略，另一方用初始策略。
        """
        env, bank = self.env, self.bank
        index = self.course.pick(self.rng) if self.course and side is None else None
        lesson = None if index is None else LESSONS[index]
        if lesson:
            loot, drill = lesson.loot, lesson.sites
        else:
            loot = side is None and self.rng.random() < LOOT_SHARE
            # 首批全为练习场地，更新前先测旧模型
            drill = not loot and not RIVAL and (self.drilling or (side is None and ((self.updates == 0 and not LOOT_SHARE) or self.rng.random() < DRILL_SHARE)))
        still = bool(lesson and lesson.still)
        site = None
        if loot:
            hidden, spread, site = 0.0, (0.0, 0.0), "hall"
        elif drill:
            # 场地随机，避免只在一个位置、一个方向上学会转身。
            site = str(self.rng.choice(list(SITES)))
            turn = 180.0 if side is not None or not self.drilling else self.turn
            hidden, spread = 0.0, lesson.spread if lesson else (max(0.0, turn - 60), turn)
        elif lesson and not lesson.box:
            hidden, spread = 0.0, lesson.spread
        else:
            hidden = self.versus if side is not None else self.rng.uniform(max(0.0, self.level - 0.3), self.level)
            spread = (0.0, 60.0)
        if loot:
            env.reset(loot=self.stash)
        else:
            env.reset(hidden, spread, site)
        minds = [Memory(), Memory()]
        phase, changed = [None, None], [0, 0]
        used, seen, k = 1, [False, False], 0
        held = np.zeros((2, 6), int)
        heard = np.zeros((2, HEARD, 2 * BANDS), np.float32)
        tracks = [dict(now=[], old=[], act=[], mask=[], logp=[], value=[], reward=[], note=[]) for _ in range(2)]
        loop, age, stale, last = [], [], 0, time.monotonic()
        while base + 2 * k + 2 <= CAPACITY:
            images, stamps, views, aims, sounds, repeated = env.observe()
            heard = np.concatenate((heard[:, 1:], np.stack(sounds)[:, None]), 1)
            stale += sum(repeated)
            # 先结算上一步到现在读到的服务端状态。
            done = env.over.is_set()
            fresh = env.history[used - 1 :]
            used += len(fresh) - 1
            if k:
                gained = [0.0, 0.0]
                for (_, a), (_, b) in zip(fresh, fresh[1:]):
                    for i, r in enumerate(outcome(a, b, False, seen)):
                        gained[i] += r
                    for i, r in enumerate(looted(a, b) if loot else ()):
                        gained[i] += r
                for i in range(2):
                    tracks[i]["reward"].append(gained[i])
            if done:
                break
            at = base + 2 * k
            bank[at : at + 2].copy_(self.encoder.encode_pair(images))
            old = base + 2 * max(0, k - BACK)
            self.sounds[at : at + 2] = torch.from_numpy(heard).cuda()
            self.zooms[at : at + 2] = torch.tensor(aims, device="cuda", dtype=torch.float32)
            # 已发出的朝向 = 画面视角减去尚未显示的右转。
            yaws = [view[1] - aim[1] for view, aim in zip(views, aims)]
            self.memories[at : at + 2] = torch.tensor([m.recall(y) for m, y in zip(minds, yaws)], device="cuda")
            if side is None:
                out = self.both(bank[old : old + 2], bank[at : at + 2], self.sounds[at : at + 2], self.zooms[at : at + 2], self.memories[at : at + 2])
            else:
                out = torch.cat([
                    self.single[int(i != side)](bank[old + i : old + i + 1], bank[at + i : at + i + 1], self.sounds[at + i : at + i + 1], self.zooms[at + i : at + i + 1], self.memories[at + i : at + i + 1])
                    for i in range(2)
                ])  # fmt: skip
            out = out.float().cpu().numpy().astype(np.float64)
            out, (value, sight, yaw, stage) = out[:, :-4], out[:, -4:].T
            sees = sight > 0.5
            for i in range(2):  # 换了要找的东西（连续几帧确认）就重新记忆
                changed[i] = changed[i] + 1 if stage[i] != phase[i] else 0
                if phase[i] is None or changed[i] >= 6:
                    minds[i] = minds[i] if phase[i] is None else Memory()
                    phase[i], changed[i] = stage[i], 0
            allowed = np.array([m.allowed(s) for m, s in zip(minds, sees)])
            self.allowed[at : at + 2] = torch.from_numpy(allowed).cuda()
            out[:, -len(SEEK) :][~allowed] = -1e9
            acts, logps = draw(self.rng, out)
            mask = np.array(masks(k))
            held = np.where(mask, acts, held)
            if still:
                held[:, 0], mask[0] = 0, False  # 本课不许移动
            held[sees, 5] = 0  # 转到一半看见了就停下，改用精细瞄准
            env.act(held.tolist(), k, stage == 2)
            for i, mind in enumerate(minds):
                mind.note(sees[i], views[i][1], yaw[i], yaws[i], SEEK[held[i, 5]] if mask[5] else 0)
            now = time.monotonic()
            loop.append((now - last) * 1000)
            age.append((now - min(stamps)) * 1000)
            last = now
            for i, track in enumerate(tracks):
                track["now"].append(at + i)
                track["old"].append(old + i)
                track["act"].append(held[i].copy())
                # 大转身期间精细水平转动不生效，不计入概率。
                used_heads = mask & np.array((True, held[i, 5] == 0, True, True, True, True))
                track["mask"].append(used_heads)
                track["logp"].append(float((logps[i] * used_heads).sum()))
                track["value"].append(float(value[i]))
                track["note"].append((stamps[i], views[i], aims[i][0]))
            k += 1
        env.finish()
        final = env.history[-1][1]
        # 循环退出时可能还有没结算的读数。
        rest = env.history[used - 1 :]
        for (_, a), (_, b) in zip(rest, rest[1:]):
            for i, r in enumerate(outcome(a, b, False, seen)):
                tracks[i]["reward"][-1] += r
            for i, r in enumerate(looted(a, b) if loot else ()):
                tracks[i]["reward"][-1] += r
        for track in tracks:
            act = np.array(track["act"])
            turn = np.stack([np.array(TURNS[n])[act[:, n + 1]] for n in (0, 1)], 1)
            turn[act[:, 5] > 0, 0] = 0  # 大转身期间精细水平转动不生效
            shake = np.abs(np.diff(turn, axis=0, prepend=turn[:1])).sum(1)
            track["reward"] = list(np.array(track["reward"]) - SHAKE * shake)
            way = np.sign(turn[:, 0])
            track["flips"] = float((way[1:] * way[:-1] < 0).mean() * 60)
        best, closing = winner(final), ending(final, LIFE)
        for i, track in enumerate(tracks):
            track["reward"][-1] += closing[i]
            track["label"], track["bearing"], track["goods"] = [], [], []
            for t, view, zoom in track.pop("note"):
                s = frame_state(env.history, t, i, view)
                focal = FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom)
                track["label"].append(label(s, focal, SCALE))
                # 最后一项：该捡的东西在右边多少度（没有则为 0）。
                aside = (view[1] - math.degrees(math.atan2(*(a - b for a, b in zip(s["item"][1::-1], s["eye"][1::-1])))) + 180) % 360 - 180
                track["goods"].append((*goods(s, focal, SCALE), aside if s["there"] else 0.0, s["stage"] if s["stage"] < 2 else 2 + (s["clip"] > 0)))
                x, y = (a - b for a, b in zip(s["target"][:2], s["eye"][:2]))
                yaw, far = math.radians(view[1]), max(1.0, math.hypot(x, y))
                track["bearing"].append((
                    (x * math.sin(yaw) - y * math.cos(yaw)) / far,
                    (x * math.cos(yaw) + y * math.sin(yaw)) / far, math.log2(far / 300),
                ))  # fmt: skip
        self.round += 1
        begin, clock = env.history[0][0], env.history[0][1][0]["time"]  # 本机时间、服务端时间
        # 稳定面对对手（连续约 0.5 秒）的开始时刻；转圈扫过不算。
        first = []
        for i in range(2):
            good = [facing(st[i]) for _, st in env.history]
            at = next((j for j in range(len(good) - STEADY + 1) if all(good[j : j + STEADY])), None)
            first.append(None if at is None else env.history[at][0] - begin)
        spin = [round(float(np.abs(np.array(SEEK)[np.array(t["act"])[::SEEK_HOLD, 5]]).sum() / max(1, k) * 60)) for t in tracks]
        quick = sum(t is not None and t <= 1.0 for t in first) / 2
        if side is None and self.drilling and not lesson:
            hardest = self.turn >= 180
            self.turn = min(180.0, max(30.0, self.turn + 10 * (quick - 0.6)))
            self.faced.append(quick) if hardest else self.faced.clear()
            if len(self.faced) == 40 and np.mean(self.faced) >= 0.9:
                self.drilling = False
                torch.save(self.agent.state_dict(), RUN / "turned.pt")
                print("转身达标，进入蓝箱阶段", flush=True)
        elif loot:
            # 双方各两件，8 秒内捡到的比例；六成为界调整难度。
            quick = np.mean([any(st[i]["stage"] >= n and st[i]["time"] - clock <= 8 for _, st in env.history) for i in range(2) for n in (1, 2)])
            self.stash = float(min(1.0, max(0.0, self.stash + 0.05 * (quick - 0.6))))
        elif side is None and not drill and (lesson is None or lesson.box):
            self.level = min(1.0, max(0.1, self.level + 0.04 * (max(s["taken"] for s in final) / LIFE - 0.6)))
        pct = lambda x: [round(float(v), 1) for v in np.percentile(x[1:], [50, 95])]
        if lesson:
            grade = score(lesson, best is not None, first, self.level, self.stash)
            if self.course.record(index, grade):
                torch.save(self.agent.state_dict(), RUN / f"lesson{index + 1}.pt")
                print(f"第 {index + 1} 课“{lesson.name}”通过，进入“{LESSONS[index + 1].name}”", flush=True)
        got = [[next((round(st[i]["time"] - clock, 1) for _, st in env.history if st[i]["stage"] >= n), None) for i in range(2)] for n in (1, 2)]
        metrics = dict(
            round=self.round, lesson=None if index is None else index + 1, grade=round(self.course.mean, 2) if lesson else None, loot=loot, stash=round(self.stash, 2), gun_s=got[0] if loot else None, ammo_s=got[1] if loot else None, drill=drill, site=site, turn=round(spread[1]), faced=[None if t is None else round(t, 2) for t in first],
            spin=spin, flips=[round(t["flips"], 1) for t in tracks], hidden=round(hidden, 2), level=round(self.level, 2), frames=k, winner=best,
            elapsed=round(final[0]["time"] - env.start, 2),
            hz=round(k / (final[0]["time"] - env.start), 1),
            damage=[round(final[1 - i]["taken"]) for i in range(2)],
            hits=[final[1 - i]["hits"] for i in range(2)],
            visible=round(float(np.mean([s["visible"] for _, st in env.history for s in st])), 2),
            inview=round(float(np.mean([l[2] for t in tracks for l in t["label"]])), 2),
            ads=round(float(np.mean([a[4] for t in tracks for a in t["act"]])), 2),
            ads_firing=round(float(np.mean([a[4] for t in tracks for a in t["act"] if a[3] == 1] or [0])), 2),
            returns=[round(sum(t["reward"]), 2) for t in tracks],
            loop_ms=pct(loop), photon_to_action_ms=pct(age), stale=round(stale / (2 * k), 2),
        )  # fmt: skip
        with (RUN / "rounds.jsonl").open("a") as f:
            f.write(json.dumps(dict(metrics=metrics, history=env.history, actions=[np.array(t["act"]).tolist() for t in tracks])) + "\n")
        return tracks, metrics

    def evaluate(self):
        side, self.evals = self.evals % 2, self.evals + 1
        _, metrics = self.play(side)
        best = metrics["winner"]
        dealt = metrics["damage"]
        metrics.update(
            side=side, score=None if best is None else int(best == side),
            lead=round((dealt[side] - dealt[1 - side]) / LIFE, 2),
        )  # fmt: skip
        self.scores.append((metrics["score"], dealt[side], dealt[1 - side]))
        s, ours, theirs = zip(*self.scores)
        print("eval", json.dumps(metrics), f"近 {len(s)} 次对初始策略：胜 {s.count(1)} 负 {s.count(0)} 平 {s.count(None)}，平均伤害 {np.mean(ours):.0f} 比 {np.mean(theirs):.0f}", flush=True)
        with (RUN / "evals.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")

    @torch.no_grad()
    def aim_error(self, now, labels):
        """训练前在新画面上测定位误差（中位数，度），相当于留出集。"""
        shown = (labels[:, 2] > 0).nonzero()[:, 0]
        if len(shown) < 10:
            return None
        ids = shown[torch.randperm(len(shown), device="cuda")[:512]]
        logits, _ = self.agent.eyes.localizer(self.bank[now[ids]].float())
        xy = self.agent.eyes.localizer.centers[logits.argmax(1)]
        return round(math.degrees(math.atan((xy - labels[ids, :2]).norm(dim=1).median().item() / FOCAL)), 2)  # 未开镜的换算，开镜时略偏大

    @torch.no_grad()
    def check_items(self, now, wares):
        """训练该批之前测：弹药栏判断正确率（缺枪、缺子弹、该换弹、能打），以及物品方向误差中位数（度）。"""
        ids = torch.randperm(len(now), device="cuda")[:1024]
        grid, truth = self.bank[now[ids]].float(), wares[ids]
        stage = truth[:, 3].long()
        hud = truth[:, 5].long()
        right = self.agent.items.status(grid).argmax(1) == hud
        scores = [right[hud == n].float().mean().item() if (hud == n).any() else -1.0 for n in range(4)]
        rows = ((stage < 2) & (truth[:, 2] > 0)).nonzero()[:, 0]
        if len(rows) < 10:
            return [*scores, -1.0]
        heat, _ = self.agent.items.find(grid[rows], stage[rows])
        miss = (self.agent.items.centers[heat.argmax(1)] - truth[rows, :2]).norm(dim=1).median().item()
        return [*scores, math.degrees(math.atan(miss / FOCAL))]

    @torch.no_grad()
    def check_hits(self, now, hurt, bearing, labels):
        """[刚中枪时认出来的比例, 没中枪时误报的比例, 中枪且对手不在画面里时左右判断对的比例]，训练该批之前测。"""
        rate = lambda good: round(good.float().mean().item(), 2) if len(good) >= 20 else None
        pick = lambda which: self.agent.hits(self.bank[now[which.nonzero()[:, 0][:512]]].float())
        side = (hurt > 0) & (labels[:, 2] == 0) & (bearing[:, 0].abs() > 0.3)
        return [rate(pick(hurt > 0)[:, 0] > 0), rate(pick(hurt == 0)[:, 0] > 0), rate(pick(side)[:, 1].sign() == bearing[side, 0][:512].sign())]

    def tell_apart(self, grid, truth):
        """直接取敌人、队友所在格子的特征教“是不是敌人”，不必等只有队友的画面。"""
        people = truth[:, 4:19].reshape(-1, 5, 3)  # 三个敌人、两个队友
        centers = self.agent.eyes.localizer.centers
        cell = (centers - people[:, :, None, :2]).square().sum(-1).argmin(-1)
        token = grid.flatten(1, 2).gather(1, cell[..., None].expand(-1, -1, grid.shape[-1]))
        guess, shown = self.agent.sight(token)[..., 0], people[..., 2]
        # 队友和敌人叠在一起时不教。
        apart = ((cell[:, 3:, None] != cell[:, None, :3]) | (shown[:, None, :3] == 0)).all(-1).float()
        foe = (nn.functional.softplus(-guess[:, :3]) * shown[:, :3]).sum() / shown[:, :3].sum().clamp(min=1)
        mate = (nn.functional.softplus(guess[:, 3:]) * shown[:, 3:] * apart).sum() / (shown[:, 3:] * apart).sum().clamp(min=1)
        return foe + mate

    def notes(self, now):
        """随画面存进回放的队友便签；双人局没有。"""
        return ()

    def assess(self, old, now):
        """一批画面的动作分布和价值；多人版用全局状态另算价值。"""
        return self.agent(torch.stack((self.bank[old], self.bank[now]), 1), self.sounds[now], self.zooms[now], self.memories[now], self.allowed[now])

    def update(self, tracks):
        join = lambda key, kind: torch.as_tensor(np.concatenate([np.asarray(t[key]) for t in tracks]), dtype=kind, device="cuda")
        now, old = join("now", torch.long), join("old", torch.long)
        act, mask = join("act", torch.long), join("mask", torch.float32)
        logp, labels = join("logp", torch.float32), join("label", torch.float32)
        bearing = join("bearing", torch.float32)
        adv = [advantages(t["reward"], t["value"]) for t in tracks]
        target = torch.as_tensor(np.concatenate([a + np.asarray(t["value"], np.float32) for a, t in zip(adv, tracks)]), device="cuda")
        adv = torch.as_tensor(np.concatenate(adv), device="cuda")
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        aim = self.aim_error(now, labels)
        wares = join("goods", torch.float32)
        hurt = join("hurt", torch.float32) if "hurt" in tracks[0] else torch.full((len(now),), -1.0, device="cuda")
        self.hit_side = self.check_hits(now, hurt, bearing, labels)
        seen = [round(v, 2) for v in self.check_items(now, wares)]
        # 该往哪边大转身：对手在画面里、或就在正前方被挡住时为 0，否则取最接近的角度。
        left_over = torch.rad2deg(torch.atan2(bearing[:, 0], bearing[:, 1])) - self.zooms[now, 1]
        left_over = (left_over + 180) % 360 - 180
        lacking = wares[:, 3] < 2
        left_over = torch.where(lacking, (wares[:, 4] - self.zooms[now, 1] + 180) % 360 - 180, left_over)
        shown = torch.where(lacking, wares[:, 2], labels[:, 2]) > 0
        choices = torch.tensor(SEEK[1:], device="cuda", dtype=torch.float32)
        # 已经朝一边转就只能接着转：标签改成沿这个方向还差多少，否则教的是不允许做的动作，会停住。
        free = self.allowed[now]
        right, left = free[:, SEEK.index(90)], free[:, SEEK.index(-90)]
        ahead = torch.where(right & ~left & (left_over < -60), left_over + 360, torch.where(left & ~right & (left_over > 60), left_over - 360, left_over))
        lesson = (ahead[:, None] - choices).abs().argmin(1) + 1
        lesson[shown | (left_over.abs() < 20)] = 0
        hidden = (labels[:, 2] == 0) & (bearing[:, 0].abs() > 0.3)
        side = None
        if hidden.sum() >= 30:
            with torch.no_grad():
                guess = self.agent.ears.where(self.agent.ears(self.sounds[now[hidden]]))[:, 0]
            side = round((guess.sign() == bearing[hidden, 0].sign()).float().mean().item(), 2)
        teach = join("teach", torch.long) if "teach" in tracks[0] else torch.full((len(now),), -1, device="cuda")
        kls, size = [], 512
        for _ in range(4):
            for ids in torch.randperm(len(now), device="cuda").split(size):
                heads, value = self.assess(old[ids], now[ids])
                m = mask[ids]
                new = sum(h.log_prob(act[ids, j]) * m[:, j] for j, h in enumerate(heads))
                entropy = sum(ENTROPY[j] * (h.entropy() * m[:, j]).mean() for j, h in enumerate(heads))
                ratio = (new - logp[ids]).exp()
                gain = torch.min(ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids]).mean()
                loss = -gain + 0.5 * nn.functional.mse_loss(value, target[ids]) - entropy
                shown_move = teach[ids] >= 0
                if shown_move.any():  # 程序示范的走位，直接模仿
                    loss = loss - TEACH * (heads[0].log_prob(teach[ids].clamp(min=0)) * shown_move).sum() / shown_move.sum()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), 0.5)
                self.optimizer.step()
                kls.append((logp[ids] - new).mean().item())
            if np.mean(kls[-4:]) > 0.03:
                break
        # 定位头：相邻帧几乎相同，每 8 帧留一帧进回放。
        keep = torch.randperm(len(now), device="cuda")[: min(len(now) // 8, REPLAY)]
        self.replay.append((self.bank[now[keep]].clone(), labels[keep], self.sounds[now[keep]].clone(), bearing[keep], self.zooms[now[keep]].clone(), self.memories[now[keep]].clone(), lesson[keep], wares[keep], hurt[keep], *self.notes(now[keep])))
        head, items, aux = self.agent.eyes.localizer, self.agent.items, []
        for j in range(self.drills):
            frames, truth, sound, toward, aims, memory, turn, ware, harm, *notes = self.replay[-1 - j % len(self.replay)]
            ids = torch.randint(len(frames), (128,), device="cuda")
            loss = head.loss(frames[ids].float(), truth[ids])
            ears = self.agent.ears
            heard = ears(sound[ids])
            where = ears.where(heard)
            sight, _ = self.agent.look(frames[ids].float(), aims[ids, :1])
            # 缺装备时“看得见”指的是要捡的东西，与执行时一致。
            stage = ware[ids, 3].long()
            with torch.no_grad():
                _, found = items.find(frames[ids].float(), stage.clamp(max=1))
                spotted = torch.where((stage < 2)[:, None], found, sight).sigmoid()
                told = self.agent.hits.told(frames[ids].float())
            seek = self.agent.seek(torch.cat((heard, where.detach(), memory[ids], spotted, nn.functional.one_hot(stage, 3).float(), told), 1))
            if notes:
                seek = seek + self.agent.talk.read(*(x[ids] for x in notes), spotted)[:, -len(SEEK) :]
            loss = loss + self.agent.hits.loss(frames[ids].float(), harm[ids], toward[ids])
            loss = loss + items.loss(frames[ids].float(), ware[ids])
            loss = loss + nn.functional.mse_loss(where, toward[ids])
            shown = (truth[ids, 2] > 0).float()
            # 多人局里九成画面都有敌人，按出现次数平衡，否则学不会“这是队友”。
            weight = torch.where(shown > 0, 0.5 / shown.mean().clamp(0.02, 1), 0.5 / (1 - shown.mean()).clamp(0.02, 1)) if self.agent.strict else None
            loss = loss + nn.functional.binary_cross_entropy_with_logits(sight[:, 0], shown, weight)
            if self.agent.strict:
                loss = loss + self.tell_apart(frames[ids].float(), truth[ids])
            loss = loss + nn.functional.cross_entropy(seek, turn[ids])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*head.parameters(), *items.parameters(), *ears.parameters(), *self.agent.sight.parameters(), *self.agent.seek.parameters(), *self.agent.hits.parameters(), *(self.agent.talk.parameters() if notes else ())], 2.0)
            self.optimizer.step()
            aux.append(loss.item())
        self.updates += 1
        row = dict(step=self.steps, stage=f"第{self.course.at + 1}课 {LESSONS[self.course.at].name} {self.course.mean:.2f}" if self.course else "转身" if self.drilling else "蓝箱", turn=round(self.turn), level=round(self.level, 2), updates=self.updates, kl=round(float(np.mean(kls)), 4), aim_error_deg=aim, hear_side=side, items=seen, stash=round(self.stash, 2), auxiliary_loss=round(float(np.mean(aux)), 3))
        if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise FloatingPointError(f"更新出现非有限值：{row}")
        torch.save(self.agent.state_dict(), RUN / "next.pt")
        (RUN / "next.pt").replace(RUN / "latest.pt")
        return row

    def fit(self):
        while self.steps < TOTAL:
            if self.updates and self.updates % 3 == 0 and self.evals < self.updates // 3 and not (self.course and self.course.at < 4) and not RIVAL:
                self.evaluate()
            tracks, frames = [], 0
            while frames < BATCH_FRAMES and frames + LONGEST < CAPACITY:
                pair, metrics = self.play(None, frames)
                tracks += pair[:1] if RIVAL else pair
                frames += 2 * metrics["frames"]
                self.steps += (1 if RIVAL else 2) * metrics["frames"]
                print("round", json.dumps(metrics), flush=True)
            began = time.monotonic()
            row = self.update(tracks)
            row["update_s"] = round(time.monotonic() - began, 1)
            with (RUN / "updates.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[jb] progress {self.steps}/{TOTAL} {row}", flush=True)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("CUDA", torch.cuda.get_device_name(0), "run", RUN, "input", WIDTH, HEIGHT, flush=True)
    encoder = Encoder()
    encoder.encode_pair([np.zeros((HEIGHT, WIDTH, 3), np.uint8)] * 2)
    RUN.mkdir(parents=True)
    if RIVAL:
        from rival_env import connect as meet

        env = meet((WIDTH, HEIGHT))
    else:
        env = connect((WIDTH, HEIGHT))
    Trainer(env, encoder).fit()


if __name__ == "__main__":
    main()
