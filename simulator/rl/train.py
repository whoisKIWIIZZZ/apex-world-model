import json
import math
import os
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.logger import configure

from actions import ACTIONS
from bridge import listen
from task import score
from vision import FOCAL, GRID, GUIDANCE, Encoder, MotionGrid

RUN = Path("runs") / time.strftime("%Y%m%d-%H%M%S")
TOTAL = 16384


def labels(s):
    # 仅给已采集的画面生成训练标签。策略执行时无法读取实体坐标。
    x, y, z = (a - b for a, b in zip(s["target"], s["eye"]))
    z += 40
    pitch, yaw, _ = map(math.radians, s["angles"])
    right = x * math.sin(yaw) - y * math.cos(yaw)
    ahead = x * math.cos(yaw) + y * math.sin(yaw)
    depth = ahead * math.cos(pitch) - z * math.sin(pitch)
    down = -ahead * math.sin(pitch) - z * math.cos(pitch)
    trigger = 0 if not s["picked"] else (1 if s["clip"] else 2)
    if depth < 30:
        return (0, 0, False, trigger)
    u, v = right * FOCAL / depth, down * FOCAL / depth
    return (u, v, abs(u) < 187 and abs(v) < 101, trigger)


class RangeEnv(gym.Env):
    def __init__(self, stream, encoder):
        self.stream = stream
        self.encoder = encoder
        self.action_space = gym.spaces.MultiDiscrete([len(h) for h in ACTIONS])
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (2, *GRID), np.float32
        )
        self.episode = 0
        self.training_labels = []
        self.examples = deque(maxlen=6)
        self.record_frames = os.environ.get("R5C_RECORD") == "1"
        self.frames = []
        if self.record_frames:
            (RUN / "frames").mkdir()

    def observe(self, packet, *, first=False, record=True):
        row, image = packet
        if record and self.record_frames:
            row["image"] = f"frames/{row['frame']}.jpg"
            self.frames.append((row["image"], image))
        grid, row["decode_ms"], row["encoder_ms"] = self.encoder.encode(image)
        obs = np.stack((grid if first else self.previous, grid))
        self.previous = grid
        return row, obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.initial, obs = self.observe(self.stream.reset(), first=True)
        self.state = self.initial["state"]
        self.episode += 1
        self.start = self.state["time"]
        self.score = 0.0
        self.history = []
        self.damage = 0
        self.pickup = None
        self.distance = self.travel = 0.0
        return obs, {}

    def step(self, action):
        old = self.state
        choice = action.tolist()
        row, obs = self.observe(self.stream.step(choice))
        self.training_labels.append(old)
        self.state = s = row["state"]
        result = score(self.start, old, s, self.damage, len(self.history) + 1)
        if result.done != row["done"]:
            raise RuntimeError("采样端与计分端的回合边界不一致")
        self.distance += math.dist(old["pos"], s["pos"])
        if s["alive"]:
            self.travel += math.dist(old["target"], s["target"])
        if s["picked"] and self.pickup is None:
            self.pickup = s["time"] - self.start
        self.damage = result.damage
        self.score += result.reward
        self.history.append(
            dict(row, action=choice, reward=round(result.reward, 4))
        )
        info = {}
        if result.done:
            info["metrics"] = self.record(result.kill, result.elapsed)
        return obs, result.reward, result.done, False, info

    def record(self, kill, elapsed):
        metrics = dict(
            episode=self.episode,
            steps=len(self.history),
            kill=kill,
            elapsed=round(elapsed, 3),
            pickup=None if self.pickup is None else round(self.pickup, 3),
            damage=self.damage,
            player_path=round(self.distance, 2),
            dummy_path=round(self.travel, 2),
            return_sum=round(self.score, 4),
        )
        for key in ("encoder_ms", "loop_ms"):
            times = [step[key] for step in self.history]
            metrics[key] = np.percentile(times, [50, 95]).round(2).tolist()
        # 在局间写入已编码的 JPEG，帧文件完整后再追加回合索引。
        for path, jpeg in self.frames:
            (RUN / path).write_bytes(jpeg)
        self.frames.clear()
        print("episode", json.dumps(metrics), flush=True)
        with (RUN / "episodes.jsonl").open("a", encoding="utf-8") as log:
            log.write(
                json.dumps(
                    dict(
                        metrics=metrics,
                        initial=self.initial,
                        steps=self.history,
                    )
                )
                + "\n"
            )
        return metrics


def save(model, name):
    temp = RUN / ("next-" + name + ".zip")
    model.save(temp)
    temp.replace(RUN / (name + ".zip"))


class RangePPO(PPO):
    @torch.no_grad()
    def collect_trial(self, env, samples):
        obs, _ = env.reset()
        first = True
        while True:
            frame = torch.as_tensor(obs[None], device=self.device)
            action, value, log_prob = self.policy(frame)
            choice = action[0].cpu().numpy()
            next_obs, reward, done, _, info = env.step(choice)
            samples.append((obs, choice, reward, first, value, log_prob))
            self.num_timesteps += 1
            if done:
                return info["metrics"]
            obs, first = next_obs, False

    def fit_trials(self, env):
        # 训练和写盘只占用局间时间。SB3 默认的自动 reset 会提前启动下一局。
        self.set_logger(configure(str(RUN), ["csv"]))
        fastest = math.inf
        while self.num_timesteps < TOTAL:
            self.policy.set_training_mode(False)
            samples = []
            while len(samples) < self.n_steps and self.num_timesteps < TOTAL:
                metrics = self.collect_trial(env, samples)
                if metrics["kill"] and metrics["elapsed"] < fastest:
                    fastest = metrics["elapsed"]
                    save(self, "best")
                    (RUN / "best.json").write_text(json.dumps(metrics) + "\n")
            # 只填入完整的真实轨迹。每批末尾都是终止状态，后续价值为零。
            self.rollout_buffer = RolloutBuffer(
                len(samples),
                self.observation_space,
                self.action_space,
                device=self.device,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
            )
            for transition in samples:
                self.rollout_buffer.add(*transition)
            samples.clear()
            self.rollout_buffer.compute_returns_and_advantage(
                last_values=torch.zeros(1), dones=np.ones(1, dtype=bool)
            )
            self._current_progress_remaining = max(
                0.0, 1 - self.num_timesteps / TOTAL
            )
            self.train()
            self.logger.dump(self.num_timesteps)

    def auxiliary(self):
        # 单环境采样顺序与 SB3 展平后的顺序一致。坐标只在此处生成训练标签。
        batch = self.env.get_attr("training_labels")[0]
        targets = torch.tensor(
            [labels(s) for s in batch], dtype=torch.float32, device=self.device
        )
        batch.clear()
        obs = self.rollout_buffer.observations
        if len(obs) != len(targets):
            raise RuntimeError("画面与训练标签数量不符")
        replay = self.env.get_attr("examples")[0]
        latest = torch.as_tensor(
            obs[:, 1], device=self.device, dtype=torch.bfloat16
        )
        replay.append((latest, targets))
        head = self.policy.features_extractor.localizer
        losses = []
        for i in range(32):
            frames, truth = replay[i % len(replay)]
            ids = torch.randint(
                len(frames), (self.batch_size,), device=self.device
            )
            loss = head.loss(frames[ids].float(), truth[ids])
            self.policy.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            self.policy.optimizer.step()
            losses.append(loss.detach())
        return torch.stack(losses).mean().item()

    def train(self):
        actor = self.policy.action_net.weight.detach()
        previous = actor.clone()
        super().train()
        ppo_delta = (actor - previous).norm().item()
        aux_loss = self.auxiliary()
        loss = float(self.logger.name_to_value["train/loss"])
        if not all(map(math.isfinite, (loss, ppo_delta, aux_loss))):
            raise FloatingPointError("策略或损失出现非有限值")
        save(self, "latest")
        row = dict(
            step=self.num_timesteps,
            updates=self._n_updates,
            loss=loss,
            ppo_delta=ppo_delta,
            auxiliary_loss=aux_loss,
        )
        with (RUN / "updates.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        print(f"[jb] progress {self.num_timesteps}/{TOTAL} {row}", flush=True)


def train(pipe, encoder):
    env = RangeEnv(pipe, encoder)
    model = RangePPO(
        "MlpPolicy",
        env,
        device="cuda:0",
        n_steps=64,
        batch_size=32,
        n_epochs=4,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.008,
        seed=42,
        policy_kwargs=dict(
            features_extractor_class=MotionGrid,
            net_arch=dict(pi=[], vf=[128]),
        ),
    )
    # PPO 学习全部动作权重。视觉头给出鼠标、扳机的初始偏好，移动由 PPO 独立探索。
    with torch.no_grad():
        actor = model.policy.action_net
        actor.weight[-GUIDANCE:, -GUIDANCE:].copy_(
            torch.eye(GUIDANCE, device=model.device)
        )
        actor.bias[0] = 3.0
        actor.bias[-2] = -2.0
    resume = os.environ.get("R5C_RESUME")
    if resume:
        model.set_parameters(resume, exact_match=True, device=model.device)
        print("restored policy and optimizer", resume, flush=True)
    _, preview = env.observe(pipe.preview(), first=True, record=False)
    model.predict(preview)
    print(
        "PPO",
        model.device,
        preview.shape,
        "feature std",
        preview.std(),
        flush=True,
    )
    model.fit_trials(env)


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    print("CUDA", gpu.name, gpu.uuid, "run", RUN, flush=True)
    encoder = Encoder()
    RUN.mkdir(parents=True)
    with listen() as simulator:
        train(simulator, encoder)


if __name__ == "__main__":
    main()
