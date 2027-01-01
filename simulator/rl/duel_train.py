"""双人自博弈：冻结 DINOv3 + PPO，双方共用一份策略，各自只看自己的画面。

网络、动作空间和优化参数与 train.py 相同；换成双人任务、奖励和采样。
每 EVAL_EVERY 回合用初始策略的副本当一次对手，只记录胜负，不参与训练。
"""

import copy
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import configure

import train as base
from bridge import Simulator, listen
from duel_task import ACTIONS, label, outcome, winner
from vision import FOCAL, GRID, GUIDANCE, Encoder, MotionGrid

TOTAL = int(os.environ.get("R5C_TOTAL", 65536))
EVAL_EVERY = 8
# 客户端和训练端在同一台 Linux 上时，直接读共享内存，不经过网络。
LOCAL = "R5C_FRAMES" in os.environ
if LOCAL:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linux"))
RUN = base.RUN = Path("runs") / time.strftime("duel-%Y%m%d-%H%M%S")
base.TOTAL = TOTAL
# train.py 的 auxiliary() 用它把状态变成定位标签。
base.labels = lambda s: label(s, FOCAL)


class DuelLink(Simulator):
    def _receive(self, op, **params):
        self.stream.write(json.dumps({"op": op, **params}).encode() + b"\n")
        self.stream.flush()
        header = self.stream.readline(16384)
        if not header:
            raise ConnectionError("Windows 端连接结束")
        row = json.loads(header)
        if row["frame"] <= self.last_frame or len(row["sizes"]) != 2:
            raise ValueError("无效的帧顺序")
        images = []
        for size in row["sizes"]:
            if not 0 < size <= 512 * 1024:
                raise ValueError("无效的帧长度")
            images.append(self.stream.read(size))
            if len(images[-1]) != size:
                raise ConnectionError("画面传输中断")
        self.last_frame = row["frame"]
        self.done = row["done"]
        return row, images

    def step(self, actions):
        if self.done:
            raise RuntimeError("调用 step 前需要 reset")
        return self._receive("step", actions=actions)


class Spaces(gym.Env):
    """只向 SB3 提供空间定义和 auxiliary() 所需的两个列表。"""

    def __init__(self):
        self.action_space = gym.spaces.MultiDiscrete([len(h) for h in ACTIONS])
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (2, *GRID), np.float32
        )
        self.training_labels = []
        self.examples = deque(maxlen=6)

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, np.float32), {}


class DuelPPO(base.RangePPO):
    def _excluded_save_params(self):
        # 连接、编码器和对照策略只在运行时使用，不进存档。
        return super()._excluded_save_params() + ["link", "encoder", "initial", "recent"]

    def observe(self, images, previous=None):
        grids = [
            self.encoder.encode(image)[0]
            if isinstance(image, bytes)
            else self.encoder.encode_image(image)[0]
            for image in images
        ]
        previous = previous or grids
        return [np.stack(pair) for pair in zip(previous, grids)], grids

    @torch.no_grad()
    def play(self, policies):
        """打一回合，返回双方各自的完整轨迹和统计。"""
        row, images = self.link.reset()
        states, start = row["states"], row["states"][0]["time"]
        initial = states
        obs, grids = self.observe(images)
        tracks, notes, log = ([], []), ([], []), []
        seen, first, ms = [False, False], True, []
        while True:
            views = torch.as_tensor(np.stack(obs), device=self.device)
            if policies[0] is policies[1]:
                outs = [o.split(1) for o in policies[0](views)]
            else:
                outs = zip(*(p(v[None]) for p, v in zip(policies, views)))
            picked = [
                (action[0].cpu().numpy(), value, log_prob)
                for action, value, log_prob in zip(*outs)
            ]
            row, images = self.link.step([p[0].tolist() for p in picked])
            rewards = outcome(states, row["states"], row["done"], seen)
            for i in range(2):
                action, value, log_prob = picked[i]
                tracks[i].append((obs[i], action, rewards[i], first, value, log_prob))
                note = states[i]
                if LOCAL:
                    # 自己的位置由客户端预测，比服务端记录早约一个时钟。
                    note = dict(note, eye=row["states"][i]["eye"])
                notes[i].append(note)
            states, first = row["states"], False
            ms.append(row["step_ms"])
            log.append(dict(actions=[p[0].tolist() for p in picked], rewards=rewards, states=states))
            if row["done"]:
                break
            obs, grids = self.observe(images, grids)
        best = winner(states)
        self.round += 1
        metrics = dict(
            round=self.round, steps=len(log), winner=best,
            elapsed=round(states[0]["time"] - start, 2),
            damage=[round(states[1 - i]["taken"]) for i in range(2)],
            hits=[states[1 - i]["hits"] for i in range(2)], seen=[s is True for s in seen],
            returns=[round(sum(t[2] for t in tracks[i]), 2) for i in range(2)],
            step_ms=np.percentile(ms, [50, 95]).round().tolist(),
        )
        with (RUN / "rounds.jsonl").open("a") as f:
            f.write(json.dumps(dict(metrics=metrics, initial=initial, steps=log)) + "\n")
        return tracks, notes, metrics

    def evaluate(self):
        side = self.evals % 2
        self.evals += 1
        policies = [self.initial, self.initial]
        policies[side] = self.policy
        _, _, metrics = self.play(policies)
        metrics.update(side=side, score=None if metrics["winner"] is None else int(metrics["winner"] == side))
        self.recent.append(metrics["score"])
        decided = [s for s in self.recent if s is not None]
        print("eval", json.dumps(metrics), f"近 {len(self.recent)} 次对初始策略：胜 {sum(decided)} 负 {len(decided) - sum(decided)} 平 {len(self.recent) - len(decided)}", flush=True)
        with (RUN / "evals.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")

    def fit(self, link, encoder):
        self.link, self.encoder = link, encoder
        self.round = self.evals = 0
        self.recent = deque(maxlen=20)
        self.initial = copy.deepcopy(self.policy)
        self.set_logger(configure(str(RUN), ["csv"]))
        env = self.env.envs[0].unwrapped
        while self.num_timesteps < TOTAL:
            self.policy.set_training_mode(False)
            samples = []
            while len(samples) < self.n_steps:
                if self.round % EVAL_EVERY == EVAL_EVERY - 1:
                    self.evaluate()
                tracks, notes, metrics = self.play([self.policy] * 2)
                # 两条轨迹首尾相接；各自以终止状态结束，优势估计不会跨越边界。
                for track, note in zip(tracks, notes):
                    samples += track
                    env.training_labels += note
                self.num_timesteps += 2 * metrics["steps"]
                print("round", json.dumps(metrics), flush=True)
            self.rollout_buffer = RolloutBuffer(
                len(samples), self.observation_space, self.action_space,
                device=self.device, gamma=self.gamma, gae_lambda=self.gae_lambda,
            )
            for transition in samples:
                self.rollout_buffer.add(*transition)
            samples.clear()
            self.rollout_buffer.compute_returns_and_advantage(
                last_values=torch.zeros(1), dones=np.ones(1, dtype=bool)
            )
            self._current_progress_remaining = max(0.0, 1 - self.num_timesteps / TOTAL)
            self.train()
            self.logger.dump(self.num_timesteps)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_properties(0)
    print("CUDA", gpu.name, "run", RUN, flush=True)
    encoder = Encoder()
    RUN.mkdir(parents=True)
    model = DuelPPO(
        "MlpPolicy", Spaces(), device="cuda:0",
        batch_size=128 if LOCAL else 64, n_steps=1024 if LOCAL else 256,
        # 本地每步 50 ms，约为 Windows 端的三分之一，折扣按时间换算。
        gamma=0.997 if LOCAL else 0.99, gae_lambda=0.98 if LOCAL else 0.95,
        n_epochs=4, learning_rate=3e-4, ent_coef=0.008, seed=42,
        policy_kwargs=dict(
            features_extractor_class=MotionGrid,
            net_arch=dict(pi=[], vf=[128]),
        ),
    )
    with torch.no_grad():
        actor = model.policy.action_net
        actor.weight[-GUIDANCE:, -GUIDANCE:].copy_(
            torch.eye(GUIDANCE, device=model.device)
        )
        # 与单人任务不同，不偏向站立不动：必须绕过集装箱才能见到对手。
        actor.bias[-2] = -2.0
    resume = os.environ.get("R5C_RESUME")
    if resume:
        model.set_parameters(resume, exact_match=True, device=model.device)
        print("restored", resume, flush=True)
    if LOCAL:
        from duel_env import connect

        model.fit(connect(), encoder)
        return
    with listen(DuelLink) as link:
        model.fit(link, encoder)


if __name__ == "__main__":
    main()
