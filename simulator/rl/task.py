import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from actions import DEADLINE, HORIZON


@dataclass(frozen=True)
class Outcome:
    done: bool
    kill: bool
    elapsed: float
    damage: int
    reward: float


def score(start, old, state, damage, step):
    if state["time"] <= old["time"]:
        raise RuntimeError("游戏时钟未推进")
    kill = (
        not state["alive"]
        and state["credited"]
        and state["picked"]
        and start <= state["death"] <= start + DEADLINE
    )
    elapsed = (state["death"] if kill else state["time"]) - start
    done = not state["alive"] or elapsed >= DEADLINE or step >= HORIZON
    # 只累计最高净伤害，避免对重复命中和回血重复计分。
    peak = damage
    if state["picked"] and (state["alive"] or kill):
        peak = max(peak, 200 - state["hp"] - state["shield"])
    reward = old["time"] - start - elapsed
    reward += (
        2 * (state["picked"] and not old["picked"]) + (peak - damage) / 50
    )
    if done:
        reward += 20 if kill else -8
    return Outcome(done, kill, elapsed, peak, float(reward))


def transitions(episode):
    # 动作保存在执行后的采样行；新回合总是从自己的初始观测开始。
    previous = episode["initial"]
    start = previous["state"]["time"]
    damage = 0
    for i, current in enumerate(episode["steps"], 1):
        result = score(start, previous["state"], current["state"], damage, i)
        if result.done != (i == len(episode["steps"])):
            raise ValueError("回合终止位置与记录不一致")
        yield previous, current["action"], current, result
        previous, damage = current, result.damage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="根据服务端状态复算靶场回合")
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    with args.file.open(encoding="utf-8") as log:
        for line in log:
            episode = json.loads(line)
            total = 0.0
            for _, _, _, outcome in transitions(episode):
                total += outcome.reward
                if outcome.done:
                    print(
                        f"#{episode['metrics']['episode']} kill={outcome.kill} "
                        f"elapsed={outcome.elapsed:.2f}s damage={outcome.damage} "
                        f"return={total:.2f}"
                    )
