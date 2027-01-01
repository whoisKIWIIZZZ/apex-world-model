"""双人对战的动作、终止条件、奖励和训练标签；两端共用，只依赖标准库。"""

import math

from actions import ACTIONS

__all__ = ["ACTIONS", "DEADLINE", "DEGREES", "HORIZON", "finished", "outcome", "label"]

DEGREES = 0.0374  # 一个鼠标计数对应的角度，与 vision.py 相同
DEADLINE = 12.0
HORIZON = 80


def finished(start, states, step, horizon=HORIZON):
    return (
        any(s["lost"] >= 0 or not s["alive"] for s in states)
        or states[0]["time"] - start >= DEADLINE
        or step >= horizon
    )


def winner(states):
    """胜者下标；超时或同一时刻互杀为 None。"""
    a, b = (s["lost"] if s["lost"] >= 0 else math.inf for s in states)
    return None if a == b else int(a < b)


def outcome(old, new, done, seen):
    """双方各自的即时奖励。伤害与胜负为零和，平局双方都按失败计。"""
    dealt = [new[1 - i]["taken"] - old[1 - i]["taken"] for i in range(2)]
    rewards = [(dealt[i] - dealt[1 - i]) / 50 for i in range(2)]
    for i in range(2):
        # 每回合第一次看到对手 +1：出生时被集装箱挡住，否则探索阶段几乎没有信号。
        if new[i]["visible"] and not seen[i]:
            seen[i] = True
            rewards[i] += 1
    if done:
        best = winner(new)
        for i in range(2):
            rewards[i] += 10 if best == i else -10
    return rewards


def label(s, focal, scale=1):
    """(u, v, 对手是否在画面内, 扳机类别)。只用于训练定位头，策略执行时不可见。

    focal 和 u、v 以输入画面的像素计；scale 是画面宽度除以 384。

    扳机类别沿用原网络的三类：0 看不到对手（不开火），1 开火，2 空弹匣换弹。
    """
    x, y, z = (a - b for a, b in zip(s["target"], s["eye"]))
    z += 40
    # view 是按鼠标输入推算的该帧视角；没有时用服务端记录的视角。
    pitch, yaw = map(math.radians, s.get("view", s["angles"])[:2])
    right = x * math.sin(yaw) - y * math.cos(yaw)
    ahead = x * math.cos(yaw) + y * math.sin(yaw)
    depth = ahead * math.cos(pitch) - z * math.sin(pitch)
    down = -ahead * math.sin(pitch) - z * math.cos(pitch)
    if depth < 15:
        return (0.0, 0.0, False, 0 if s["clip"] else 2)
    u, v = right * focal / depth, down * focal / depth
    inside = abs(u) < 187 * scale and abs(v) < 101 * scale
    # 开局高亮时隔墙也能看到轮廓：用于学习定位，但不算可以射击。
    shown = inside and (s["visible"] or s.get("lit", False))
    fire = inside and s["visible"]
    return (u, v, shown, (1 if fire else 0) if s["clip"] else 2)
