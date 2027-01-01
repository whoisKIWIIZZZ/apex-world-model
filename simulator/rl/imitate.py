"""从真人录像学走位、转动、开火和开镜。

    python imitate.py <录像目录> <起点存档> <输出存档> [style]

加 style 只学走位和开镜，瞄准、开火和视觉部分保持原样。

录像目录里有 <段>.mp4、<段>.jsonl（record_player.py 的输出）和 rounds*.jsonl（对战时服务端的记录）。
每六回合留一回合检验，不参与训练。录像没有声音，所以声音、大转身和价值部分不动。
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from duel_realtime import ACTED, FOCAL, HEARD, Agent, label  # noqa: I001
from human_labels import Person
from realtime_env import BANDS, WINDOW, frame_state, spectrum
from vision import GRID, HEIGHT, PAD, SCALE, WIDTH, ZOOM_FOCAL, ZOOM_TURN, Encoder

STRIDE, BACK = 6, 3
HOLD_OUT = 6


def clock(notes):
    """本机时间 → 服务端时间。服务端时间每 50 ms 跳一次，查询落在一跳中间。"""
    rows = [n for n in notes if "server" in n and n["after"] - n["before"] < 0.08]
    return float(np.median([n["server"] + 0.025 - (n["before"] + n["after"]) / 2 for n in rows]))


def hide(image):
    """遮掉真人画面里策略看不到的东西：左上角的坐标和小地图、顶部的硬件监控条。用旁边的画面镜像填上。"""
    image[:10] = image[10:20][::-1]
    image[:122, :122] = image[:122, 122:244][:, ::-1]
    return image


def load(folder):
    """逐段读取，返回每回合的 (画面列表, 时刻, 历史)。"""
    rounds = [json.loads(l) for f in sorted(folder.glob("rounds*.jsonl")) for l in f.open()]
    rounds.sort(key=lambda r: r["history"][0][1][1]["time"])
    out = []
    for video in sorted(folder.glob("*.mp4")):
        notes = [json.loads(l) for l in video.with_suffix(".jsonl").open()]
        shift = clock(notes)
        stamps = [n["t"] + shift for n in notes if "frame" in n]
        reader, at = cv2.VideoCapture(str(video)), 0
        for r in rounds:
            history = [(s[1]["time"], s) for _, s in r["history"]]
            begin, end = history[0][0], history[-1][0]
            ids = [k for k, t in enumerate(stamps) if begin <= t <= end]
            if len(ids) < 60 or stamps[0] > begin or stamps[-1] < end:
                continue
            while at < ids[0]:
                reader.grab()
                at += 1
            images = []
            for _ in ids:
                ok, image = reader.read()
                at += 1
                if not ok:
                    raise RuntimeError(f"{video} 比时刻记录短")
                images.append(hide(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            out.append(dict(images=images, times=[stamps[k] for k in ids], history=history, person=Person([s[1] for _, s in history]), video=video.name))
        print(video.name, "时钟差", round(shift, 3), "累计回合", len(out), flush=True)
    return out


def align(rounds):
    """用画面位移核对：录像比服务端记录早或晚多少，以及画面焦距（768 宽的像素）。"""
    window = cv2.createHanningWindow((384, 90), cv2.CV_32F)
    moved, when = [], []
    for r in rounds[::4]:
        gray = [cv2.resize(i[60:240], (384, 90), interpolation=cv2.INTER_AREA) for i in r["images"]]
        gray = [cv2.cvtColor(g, cv2.COLOR_RGB2GRAY).astype(np.float32) for g in gray]
        for k in range(1, len(gray)):
            if r["person"].at(r["times"][k])["zoom"] < 0.02:
                moved.append(2 * cv2.phaseCorrelate(gray[k - 1], gray[k], window)[0][0])
                when.append((r["person"], r["times"][k - 1], r["times"][k]))
    moved = np.array(moved)
    best = None
    for ms in range(-200, 201, 5):
        turn = np.array([p.view(b + ms / 1000)[1] - p.view(a + ms / 1000)[1] for p, a, b in when])
        use = (abs(turn) > 0.3) & (abs(turn) < 4) & (abs(moved) < 60)
        score = np.corrcoef(turn[use], moved[use])[0, 1]
        if best is None or score > best[0]:
            best = score, ms, np.median(moved[use] / np.radians(turn[use])), int(use.sum())
    print("画面与服务端视角：相关 %.2f，时间差 %d ms，焦距约 %.0f 像素（策略用 %.0f），%d 帧" % (*best[:3], FOCAL, best[3]), flush=True)
    return best


def soft(value, bins):
    """落在两档之间时按距离分给相邻两档，期望值不变。"""
    order = np.argsort(bins)
    b = np.asarray(bins)[order]
    value = min(max(value, b[0]), b[-1])
    k = min(max(int(np.searchsorted(b, value, "right")), 1), len(b) - 1)
    w = (value - b[k - 1]) / (b[k] - b[k - 1])
    out = np.zeros(len(b), np.float32)
    out[order[k - 1]], out[order[k]] = 1 - w, w
    return out


def examples(rounds, delay, across, upward):
    rows = []
    for n, r in enumerate(rounds):
        p = r["person"]
        yaw = [s["angles"][1] for s in p.rows]
        if max(yaw) - min(yaw) < 3:
            continue  # 人不在
        for k in range(BACK, len(r["images"]) - 6, STRIDE):
            t = r["times"][k] + delay
            zoom = p.at(t)["zoom"]
            scale = 1 + (ZOOM_TURN - 1) * zoom
            right, down = p.turn(t)
            state = frame_state(r["history"], t, 1, p.view(t))
            rows.append(dict(
                round=n, k=k, zoom=zoom, right=right, down=down, scale=scale,
                move=p.move(t), key=p.key(t), aim=p.aims(t),
                dx=soft(right / scale, across), dy=soft(down / scale, upward),
                label=label(state, FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom), SCALE),
            ))  # fmt: skip
    return rows


@torch.no_grad()
def encode(encoder, rounds, rows):
    """(样本, 2, 网格) 的特征，放显存（每个样本约 4 MB）。"""
    bank = torch.empty((len(rows), 2, *GRID), dtype=torch.bfloat16, device="cuda")
    for at in range(0, len(rows), 16):
        part = rows[at : at + 16]
        images = np.stack([rounds[r["round"]]["images"][r["k"] - d] for r in part for d in (BACK, 0)])
        x = torch.from_numpy(images).cuda().float()
        x = nn.functional.pad(x.permute(0, 3, 1, 2), (0, 0, PAD, PAD), mode="replicate").permute(0, 2, 3, 1)
        x = ((x - encoder.mean) * encoder.scale).to(torch.bfloat16).permute(0, 3, 1, 2)
        tokens = encoder.net.forward_features(x)[:, encoder.net.num_prefix_tokens :]
        bank[at : at + len(part)] = tokens.reshape(len(part), 2, *GRID)
    return bank


class Lessons:
    def __init__(self, rows, bank):
        pick = lambda key, kind: torch.tensor(np.array([r[key] for r in rows]), dtype=kind, device="cuda")
        self.bank = bank
        self.zoom = pick("zoom", torch.float32)[:, None]
        self.move, self.key, self.aim = (pick(k, torch.long) for k in ("move", "key", "aim"))
        self.dx, self.dy = pick("dx", torch.float32), pick("dy", torch.float32)
        self.right, self.scale = pick("right", torch.float32), pick("scale", torch.float32)
        self.label = pick("label", torch.float32)
        self.test = pick("round", torch.long) % HOLD_OUT == HOLD_OUT - 1
        self.quiet = torch.from_numpy(spectrum(np.zeros((WINDOW, 2), np.float32))).cuda().expand(HEARD, -1)

    def run(self, agent, ids):
        pairs = self.bank[ids]
        n = len(ids)
        aim = torch.cat((self.zoom[ids], torch.zeros(n, 2, device="cuda")), 1)
        out = agent.evaluate(pairs, self.quiet.expand(n, -1, -1), aim, torch.zeros(n, 5, device="cuda"))[0]
        return pairs, out.split([*ACTED, out.shape[1] - sum(ACTED)], 1)

    def loss(self, heads, ids, weights):
        ce = nn.functional.cross_entropy
        return torch.stack((
            ce(heads[0], self.move[ids], weight=weights[0]), ce(heads[1], self.dx[ids]), ce(heads[2], self.dy[ids]),
            ce(heads[3], self.key[ids], weight=weights[1]), ce(heads[4], self.aim[ids], weight=weights[2]),
        ))  # fmt: skip

    @torch.no_grad()
    def report(self, agent, ids, across, name):
        parts = [[h.float() for h in self.run(agent, i)[1]] for i in ids.split(256)]
        heads = [torch.cat(h) for h in zip(*parts)]
        loss = self.loss(heads, ids, (None, None, None))
        turn = (heads[1].softmax(1) @ torch.tensor(across, device="cuda", dtype=torch.float32)) * self.scale[ids]
        truth = self.right[ids]
        big = truth.abs() > 0.5  # 每秒 30 度以上
        fire = heads[3].softmax(1)[:, 1]
        shot = self.key[ids] == 1
        rank = fire.argsort().argsort().float()
        auc = ((rank[shot].mean() - (shot.sum() - 1) / 2) / (~shot).sum()).item()
        shown = self.label[ids][:, 2] > 0
        out = dict(
            loss=[round(v, 3) for v in loss.tolist()],
            move_acc=(heads[0].argmax(1) == self.move[ids]).float().mean().item(),
            turn_corr=torch.corrcoef(torch.stack((turn, truth)))[0, 1].item(),
            turn_side=(turn[big].sign() == truth[big].sign()).float().mean().item(),
            turn_side_hidden=(turn[big & ~shown].sign() == truth[big & ~shown].sign()).float().mean().item(),
            fire_auc=auc, aim_acc=(heads[4].argmax(1) == self.aim[ids]).float().mean().item(),
        )  # fmt: skip
        print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}), flush=True)
        return loss.sum().item()


def main(folder, start, target, parts="all"):
    torch.manual_seed(0)
    rounds = load(Path(folder))
    _, ms, _, _ = align(rounds)
    agent = Agent().cuda()
    agent.restore(start)
    eyes = agent.eyes.localizer
    across, upward = eyes.horizontal.tolist(), eyes.vertical.tolist()
    rows = examples(rounds, ms / 1000, across, upward)
    print("样本", len(rows), "走位分布", np.bincount([r["move"] for r in rows], minlength=12).tolist(), "扳机", np.bincount([r["key"] for r in rows], minlength=4).tolist(), "开镜", round(float(np.mean([r["aim"] for r in rows])), 2), "看得见", round(float(np.mean([r["label"][2] for r in rows])), 2), flush=True)
    bank = encode(Encoder(), rounds, rows)
    data = Lessons(rows, bank)
    train, test = (~data.test).nonzero()[:, 0], data.test.nonzero()[:, 0]
    print("训练", len(train), "检验", len(test), flush=True)
    common = data.move[train].bincount(minlength=12).argmax()
    print("总猜最常见的走位：", round((data.move[test] == common).float().mean().item(), 3), "总猜不开镜：", round((data.aim[test] == 0).float().mean().item(), 3), flush=True)

    def balance(values, size):  # 少见的类别略微加权
        count = values[train].bincount(minlength=size).float()
        weight = (count.sum() / count.clamp(min=20)).sqrt()
        return weight / (weight * count).sum() * count.sum()

    weights = balance(data.move, 12), balance(data.key, 4), balance(data.aim, 2)
    best = data.report(agent, test, across, "学之前（检验）")
    first = {k: v.clone() for k, v in agent.state_dict().items()}
    learn = [*agent.eyes.project.parameters(), *agent.eyes.spatial.parameters()]
    groups = [dict(params=agent.actor.parameters(), lr=1e-3)]
    if parts == "all":
        groups += [dict(params=learn, lr=3e-4), dict(params=eyes.parameters(), lr=1e-4)]
    else:  # 冻结的部分不能留下梯度，否则会一直累加、把裁剪后的步长压没
        agent.requires_grad_(False)
        agent.actor.requires_grad_(True)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-2)
    # 只学走位和开镜时，中间的转动和扳机各行每步后还原。
    fixed = slice(ACTED[0], sum(ACTED[:4])) if parts == "style" else slice(0, 0)
    rows_kept = agent.actor.weight[fixed].detach().clone(), agent.actor.bias[fixed].detach().clone()
    # 声音的 64+3 列：录像里没有声音，保持原值。
    hush = slice(agent.eyes.features_dim + 2, agent.eyes.features_dim + 2 + 67)
    sounds = agent.actor.weight[:, hush].detach().clone()
    kept, stale = first, 0
    for epoch in range(150):
        for ids in train[torch.randperm(len(train), device="cuda")].split(256):
            pairs, heads = data.run(agent, ids)
            loss = data.loss(heads, ids, weights).sum() + eyes.loss(pairs[:, 1].float(), data.label[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                agent.actor.weight[:, hush] = sounds
                agent.actor.weight[fixed], agent.actor.bias[fixed] = rows_kept
        score = data.report(agent, test, across, f"第 {epoch + 1} 遍（检验）")
        if not math.isfinite(score):
            raise FloatingPointError("损失非有限值")
        if score < best:
            best, stale, kept = score, 0, {k: v.clone() for k, v in agent.state_dict().items()}
        else:
            stale += 1
            if stale == 10:
                break
    agent.load_state_dict(kept)
    data.report(agent, train[:: max(1, len(train) // 2000)], across, "最佳（训练集）")
    data.report(agent, test, across, "最佳（检验）")
    torch.save(agent.state_dict(), target)
    print("已保存", target, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
