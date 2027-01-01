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

from duel_task import ACTIONS, label, outcome, winner
from vision import ZOOM_FOCAL, FOCAL, GRID, GUIDANCE, HEIGHT, SCALE, WIDTH, Encoder, MotionGrid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linux"))
from realtime_env import BANDS, connect, frame_state  # noqa: E402

TOTAL = int(os.environ.get("R5C_TOTAL", 1_000_000))
RUN = Path("runs") / time.strftime("rt-%Y%m%d-%H%M%S")
HEADS = [*(len(h) for h in ACTIONS), 2]  # 最后一个头：是否开镜
MOVE_HOLD, KEY_HOLD, AIM_HOLD = 6, 3, 12
HEARD = 30  # 听最近 30 步（0.5 秒）
BACK = 3  # 运动特征与 3 帧（50 ms）前的画面比较
CAPACITY = 7000  # 一批最多保存的画面数，约 14 GB 显存
BATCH_FRAMES = 4000
GAMMA, LAMBDA = 0.999, 0.993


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


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        space = gym.spaces.Box(-np.inf, np.inf, (2, *GRID), np.float32)
        self.eyes = MotionGrid(space)
        self.ears = Ears()
        # 顺序：运动、视觉引导（与旧存档一致），然后开镜偏好、开镜程度、听觉。
        size = self.eyes.features_dim + 2 + 64 + 3
        self.actor = nn.Linear(size, sum(HEADS))
        self.critic = nn.Sequential(nn.Linear(size, 128), nn.Tanh(), nn.Linear(128, 1))
        with torch.no_grad():
            nn.init.orthogonal_(self.actor.weight, 0.01)
            self.actor.bias.zero_()
            # 视觉头给出瞄准和扳机的初始偏好，移动由 PPO 探索。
            seen = self.eyes.features_dim
            self.actor.weight[-GUIDANCE - 2 : -2, seen - GUIDANCE : seen].copy_(torch.eye(GUIDANCE))
            self.actor.bias[-4] = -2.0
            self.actor.weight[-1, seen] = 1.0

    def features(self, pairs, sound, zoom):
        eyes = self.eyes(pairs.float(), zoom)
        # 扳机偏好里“开火”比“看不到人”高多少，就多倾向开镜。
        ready = (eyes[:, -3:-2] - eyes[:, -4:-3]).clamp(-3, 3)
        ears = self.ears(sound)
        return torch.cat((eyes, ready, zoom, ears, self.ears.where(ears).detach()), 1)

    def restore(self, path):
        """载入存档；动作头或输入比存档多时，多出的部分保持初始值。"""
        own, saved = self.state_dict(), torch.load(path, weights_only=True, map_location="cuda")
        for name, value in saved.items():
            part = own[name][tuple(slice(n) for n in value.shape)]
            if part.shape != value.shape:
                raise ValueError(f"存档与网络不符：{name}")
            if name in ("actor.weight", "critic.0.weight"):
                own[name][: len(value)] = 0
            part.copy_(value)
        print("restored", path, "新增", sorted(own.keys() - saved.keys()), flush=True)

    def forward(self, pairs, sound, zoom):
        x = self.features(pairs, sound, zoom)
        heads = [Categorical(logits=l) for l in self.actor(x).split(HEADS, 1)]
        return heads, self.critic(x)[:, 0]


class Fast:
    """策略推理的 CUDA 图：省去逐个算子的调度开销。权重原地更新，无需重新捕获。"""

    def __init__(self, agent, count):
        self.pairs = torch.zeros((count, 2, *GRID), dtype=torch.bfloat16, device="cuda")
        self.sound = torch.zeros((count, HEARD, 2 * BANDS), device="cuda")
        self.zoom = torch.zeros((count, 1), device="cuda")
        self.agent = agent
        with torch.no_grad():
            for _ in range(3):
                self.run()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.run()

    def run(self):
        x = self.agent.features(self.pairs, self.sound, self.zoom)
        return torch.cat((self.agent.actor(x), self.agent.critic(x)), 1)

    def __call__(self, old, now, sound, zoom):
        self.pairs[:, 0].copy_(old)
        self.pairs[:, 1].copy_(now)
        self.sound.copy_(sound)
        self.zoom.copy_(zoom)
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
    """第 k 帧哪些动作头重新选择：移动、水平、垂直、扳机、开镜。"""
    return (k % MOVE_HOLD == 0, True, True, k % KEY_HOLD == 0, k % AIM_HOLD == 0)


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
        self.initial = copy.deepcopy(self.agent).eval()
        self.optimizer = torch.optim.Adam(self.agent.parameters(), 3e-4, eps=1e-5)
        self.bank = torch.empty((CAPACITY, *GRID), dtype=torch.bfloat16, device="cuda")
        self.sounds = torch.zeros((CAPACITY, HEARD, 2 * BANDS), device="cuda")
        self.zooms = torch.zeros((CAPACITY, 1), device="cuda")
        self.both = Fast(self.agent, 2)
        self.single = [Fast(self.agent, 1), Fast(self.initial, 1)]
        self.rng = np.random.default_rng(42)
        self.replay = deque(maxlen=6)
        self.round = self.steps = self.evals = self.updates = 0
        self.scores = deque(maxlen=20)
        # 出生点难度：0 空地相对，1 箱子两端。分出胜负就加一点，否则减一点，
        # 稳定在约六成回合能分胜负的位置；评估始终用 1。
        self.level = float(os.environ.get("R5C_LEVEL", 0.5))

    @torch.no_grad()
    def play(self, side=None, base=0):
        """打一回合；画面特征写入 bank[base:]，返回双方轨迹。

        side 不为 None 时只有该方用当前策略，另一方用初始策略。
        """
        env, bank = self.env, self.bank
        hidden = 1.0 if side is not None else self.rng.uniform(max(0.0, self.level - 0.3), self.level)
        env.reset(hidden)
        used, seen, k = 1, [False, False], 0
        held = np.zeros((2, 5), int)
        heard = np.zeros((2, HEARD, 2 * BANDS), np.float32)
        tracks = [dict(now=[], old=[], act=[], mask=[], logp=[], value=[], reward=[], note=[]) for _ in range(2)]
        loop, age, stale, last = [], [], 0, time.monotonic()
        while base + 2 * k + 2 <= CAPACITY:
            images, stamps, views, zooms, sounds, repeated = env.observe()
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
                for i in range(2):
                    tracks[i]["reward"].append(gained[i])
            if done:
                break
            at = base + 2 * k
            bank[at : at + 2].copy_(self.encoder.encode_pair(images))
            old = base + 2 * max(0, k - BACK)
            self.sounds[at : at + 2] = torch.from_numpy(heard).cuda()
            self.zooms[at : at + 2, 0] = torch.tensor(zooms, device="cuda", dtype=torch.float32)
            if side is None:
                out = self.both(bank[old : old + 2], bank[at : at + 2], self.sounds[at : at + 2], self.zooms[at : at + 2])
            else:
                out = torch.cat([
                    self.single[int(i != side)](bank[old + i : old + i + 1], bank[at + i : at + i + 1], self.sounds[at + i : at + i + 1], self.zooms[at + i : at + i + 1])
                    for i in range(2)
                ])  # fmt: skip
            out = out.float().cpu().numpy().astype(np.float64)
            acts, logps = draw(self.rng, out[:, :-1])
            mask = np.array(masks(k))
            held = np.where(mask, acts, held)
            env.act(held.tolist())
            now = time.monotonic()
            loop.append((now - last) * 1000)
            age.append((now - min(stamps)) * 1000)
            last = now
            for i, track in enumerate(tracks):
                track["now"].append(at + i)
                track["old"].append(old + i)
                track["act"].append(held[i].copy())
                track["mask"].append(mask)
                track["logp"].append(float((logps[i] * mask).sum()))
                track["value"].append(float(out[i, -1]))
                track["note"].append((stamps[i], views[i], zooms[i]))
            k += 1
        env.finish()
        final = env.history[-1][1]
        # 循环退出时可能还有没结算的读数。
        rest = env.history[used - 1 :]
        for (_, a), (_, b) in zip(rest, rest[1:]):
            for i, r in enumerate(outcome(a, b, False, seen)):
                tracks[i]["reward"][-1] += r
        best = winner(final)
        for i, track in enumerate(tracks):
            track["reward"][-1] += 10 if best == i else -10
            track["label"], track["bearing"] = [], []
            for t, view, zoom in track.pop("note"):
                s = frame_state(env.history, t, i, view)
                track["label"].append(label(s, FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom), SCALE))
                x, y = (a - b for a, b in zip(s["target"][:2], s["eye"][:2]))
                yaw, far = math.radians(view[1]), max(1.0, math.hypot(x, y))
                track["bearing"].append((
                    (x * math.sin(yaw) - y * math.cos(yaw)) / far,
                    (x * math.cos(yaw) + y * math.sin(yaw)) / far, math.log2(far / 300),
                ))  # fmt: skip
        self.round += 1
        if side is None:
            self.level = min(1.0, max(0.1, self.level + (0.02 if best is not None else -0.03)))
        pct = lambda x: [round(float(v), 1) for v in np.percentile(x[1:], [50, 95])]
        metrics = dict(
            round=self.round, hidden=round(hidden, 2), level=round(self.level, 2), frames=k, winner=best,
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
        metrics.update(side=side, score=None if best is None else int(best == side))
        self.scores.append(metrics["score"])
        s = list(self.scores)
        print("eval", json.dumps(metrics), f"近 {len(s)} 次对初始策略：胜 {s.count(1)} 负 {s.count(0)} 平 {s.count(None)}", flush=True)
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
        hidden = (labels[:, 2] == 0) & (bearing[:, 0].abs() > 0.3)
        side = None
        if hidden.sum() >= 30:
            with torch.no_grad():
                guess = self.agent.ears.where(self.agent.ears(self.sounds[now[hidden]]))[:, 0]
            side = round((guess.sign() == bearing[hidden, 0].sign()).float().mean().item(), 2)
        kls, size = [], 512
        for _ in range(4):
            for ids in torch.randperm(len(now), device="cuda").split(size):
                heads, value = self.agent(torch.stack((self.bank[old[ids]], self.bank[now[ids]]), 1), self.sounds[now[ids]], self.zooms[now[ids]])
                m = mask[ids]
                new = sum(h.log_prob(act[ids, j]) * m[:, j] for j, h in enumerate(heads))
                entropy = sum((h.entropy() * m[:, j]).mean() for j, h in enumerate(heads))
                ratio = (new - logp[ids]).exp()
                gain = torch.min(ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids]).mean()
                loss = -gain + 0.5 * nn.functional.mse_loss(value, target[ids]) - 0.008 * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), 0.5)
                self.optimizer.step()
                kls.append((logp[ids] - new).mean().item())
            if np.mean(kls[-4:]) > 0.03:
                break
        # 定位头：相邻帧几乎相同，每 8 帧留一帧进回放。
        keep = torch.randperm(len(now), device="cuda")[: len(now) // 8]
        self.replay.append((self.bank[now[keep]].clone(), labels[keep], self.sounds[now[keep]].clone(), bearing[keep]))
        head, aux = self.agent.eyes.localizer, []
        for j in range(60):
            frames, truth, sound, toward = self.replay[-1 - j % len(self.replay)]
            ids = torch.randint(len(frames), (128,), device="cuda")
            loss = head.loss(frames[ids].float(), truth[ids])
            ears = self.agent.ears
            loss = loss + nn.functional.mse_loss(ears.where(ears(sound[ids])), toward[ids])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*head.parameters(), *ears.parameters()], 2.0)
            self.optimizer.step()
            aux.append(loss.item())
        self.updates += 1
        row = dict(step=self.steps, level=round(self.level, 2), updates=self.updates, kl=round(float(np.mean(kls)), 4), aim_error_deg=aim, hear_side=side, auxiliary_loss=round(float(np.mean(aux)), 3))
        if not all(math.isfinite(v) for v in row.values() if v is not None):
            raise FloatingPointError(f"更新出现非有限值：{row}")
        torch.save(self.agent.state_dict(), RUN / "next.pt")
        (RUN / "next.pt").replace(RUN / "latest.pt")
        return row

    def fit(self):
        while self.steps < TOTAL:
            if self.updates and self.updates % 3 == 0 and self.evals < self.updates // 3:
                self.evaluate()
            tracks, frames = [], 0
            while frames < BATCH_FRAMES and frames + 1700 < CAPACITY:
                pair, metrics = self.play(None, frames)
                tracks += pair
                frames += 2 * metrics["frames"]
                self.steps += 2 * metrics["frames"]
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
    Trainer(connect((WIDTH, HEIGHT)), encoder).fit()


if __name__ == "__main__":
    main()
