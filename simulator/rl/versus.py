"""两个存档对打，交替左右，不训练。

    python versus.py <甲> <乙> [回合数] [隔箱程度，可多个，逗号分隔]
"""

import json
import sys

import numpy as np

import duel_realtime as duel


def main(ours, theirs, count="24", levels="0,1"):
    encoder = duel.Encoder()
    encoder.encode_pair([np.zeros((duel.HEIGHT, duel.WIDTH, 3), np.uint8)] * 2)
    duel.RUN.mkdir(parents=True)
    trainer = duel.Trainer(duel.connect((duel.WIDTH, duel.HEIGHT)), encoder)
    trainer.agent.restore(ours)  # 权重原地更新，推理图不用重新捕获
    trainer.initial.restore(theirs)
    levels = [float(v) for v in levels.split(",")]
    table = {v: [] for v in levels}
    for k in range(int(count)):
        level, side = levels[k // 2 % len(levels)], k % 2
        trainer.versus = level
        _, m = trainer.play(side)
        won = m["winner"]
        row = dict(won=None if won is None else won == side, ours=m["damage"][side], theirs=m["damage"][1 - side])
        table[level].append(row)
        print("round", k + 1, json.dumps(dict(level=level, side=side, **row, seconds=m["elapsed"], flips=m["flips"])), f"[jb] progress {k + 1}/{count}", flush=True)
    for level, rows in table.items():
        wins = [r["won"] for r in rows]
        print(f"隔箱 {level}：甲胜 {wins.count(True)} 负 {wins.count(False)} 平 {wins.count(None)}，平均伤害 {np.mean([r['ours'] for r in rows]):.0f} 比 {np.mean([r['theirs'] for r in rows]):.0f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
