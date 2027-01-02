"""多人小队对战的标签、奖励和全局状态。只依赖标准库。

一份读数是按玩家排列的列表，前一半是甲队；字段见 linux/squads.py 的 read。
"""

import bisect
import math
import os

from duel_task import label

LIFE = float(os.environ.get("R5C_LIFE", 200))
DEADLINE = 20.0
SHARE = 0.7  # 奖励里全队平均所占比例，其余是个人的
STEADY = 10
CHEST = 0.65  # 瞄准点在脚底到眼睛的几成高
AHEAD = 0.05  # 自己的位置由客户端预测，比服务端记录早约一个时钟
MATES, FOES = 2, 3  # 全局状态按 3v3 留位置，人少时补零


def side(i, count):
    return i * 2 // count


def group(rows, i, same):
    """同一块场地上的队友（含自己）或对手。没有 lane 字段时只有一块场地。"""
    n, lane = len(rows), rows[i].get("lane")
    return [j for j in range(n) if (side(j, n) == side(i, n)) == same and rows[j].get("lane") == lane]


def foes(rows, i):
    return [j for j in group(rows, i, False) if not rows[j]["out"]]


def left(rows):
    """两队各剩几人。"""
    n = len(rows)
    return [sum(not r["out"] for j, r in enumerate(rows) if side(j, n) == s) for s in (0, 1)]


def finished(start, rows, deadline=DEADLINE):
    return not all(left(rows)) or rows[0]["time"] - start >= deadline


def winner(rows):
    """全歼对方的队；超时为 None。"""
    a, b = left(rows)
    return None if bool(a) == bool(b) else int(b > 0)


def turned(me, foe):
    """对手相对准星的水平角（度），右为正。"""
    x, y = (a - b for a, b in zip(foe["pos"][:2], me["eye"][:2]))
    return (me["angles"][1] - math.degrees(math.atan2(y, x)) + 180) % 360 - 180


def facing(rows, i):
    return any(abs(turned(rows[i], rows[j])) < 45 for j in rows[i]["see"])


def outcome(old, new, seen):
    """每人的即时奖励：伤害差 / 50，按 SHARE 混合全队平均与个人。seen 记录每人是否已稳定看到过对手。"""
    n = len(new)
    own = [
        (b["dealt"] - a["dealt"] - b["taken"] + a["taken"]) / 50 + 2 * (b["downs"] - a["downs"])
        - 2 * (b["out"] and not a["out"])
        for a, b in zip(old, new)
    ]  # fmt: skip
    out = []
    for i in range(n):
        team = group(new, i, True)
        r = SHARE * sum(own[j] for j in team) / len(team) + (1 - SHARE) * own[i]
        if seen[i] is not True:
            seen[i] = seen[i] + 1 if facing(new, i) else 0
            if seen[i] >= STEADY:
                seen[i] = True
                r += 1
        out.append(r)
    return out


def settled(rows, i):
    """这块场地是否已分出胜负：胜 1，负 −1，未分 0。"""
    ours, theirs = (any(not rows[j]["out"] for j in group(rows, i, same)) for same in (True, False))
    return int(ours) - int(theirs)


def ending(rows):
    """胜 +10、负 −10；超时按全队造成的伤害计，与双人版相同。各场地分别结算。"""
    out = []
    for i in range(len(rows)):
        if best := settled(rows, i):
            out.append(10.0 * best)
        else:
            dealt = sum(rows[j]["dealt"] for j in group(rows, i, True))
            out.append(-10 * (1 - min(1.0, dealt / (LIFE * len(group(rows, i, False))))))
    return out


def moment(history, times, t):
    """时刻 t 所有人的状态；位置和眼睛线性插值，其余取较近的一次。"""
    k = min(max(1, bisect.bisect_left(times, t)), len(history) - 1)
    (t0, a), (t1, b) = history[k - 1], history[k]
    w = min(1.0, max(0.0, (t - t0) / (t1 - t0))) if t1 > t0 else 0.0
    rows = []
    for old, new in zip(a, b):
        row = dict(new if w > 0.5 else old)
        for key in ("pos", "eye"):
            row[key] = [p + w * (q - p) for p, q in zip(old[key], new[key])]
        rows.append(row)
    return rows


def aims(history, times, t, i, view, focal, scale):
    """一帧画面的监督：(准星该对的对手, 所有看得见的人, 看得见的队友们, 最近对手的方位)。

    准星对离画面中心最近的可见对手，避免在两个人之间来回换。
    第一项是 duel_task.label 的 (u, v, 看得见, 扳机类别)；
    第二项依次为三个对手、两个队友，各占 (u, v, 看得见) 三个数，人少时补零。
    """
    rows = moment(history, times, t)
    eye = moment(history, times, t + AHEAD)[i]["eye"]
    me = rows[i]

    def mark(j, visible):
        # label 对准脚底上方 40，那是站着的胸口；蹲下时眼睛才 32 高，按眼睛高度换算
        x, y, z = rows[j]["pos"]
        z += CHEST * (rows[j]["eye"][2] - z) - 40
        return label(dict(target=(x, y, z), eye=eye, view=view, angles=view, visible=visible, clip=me["clip"]), focal, scale)

    alive = foes(rows, i)
    shown = [m for m in (mark(j, True) for j in me["see"] if j in alive) if m[2]]
    best = min(shown, key=lambda m: math.hypot(m[0], m[1]), default=(0.0, 0.0, False, 2 if me["clip"] == 0 else 0))
    mates = [m[:2] for m in (mark(j, True) for j in me["near"]) if m[2]]
    spots = []
    for room, marks in ((FOES, [m[:2] for m in shown]), (MATES, mates)):
        for k in range(room):
            spots += [*marks[k], 1.0] if k < len(marks) else [0.0, 0.0, 0.0]
    toward = (0.0, 1.0, 0.0)
    if alive:
        x, y = min(((rows[j]["pos"][0] - eye[0], rows[j]["pos"][1] - eye[1]) for j in alive), key=lambda d: math.hypot(*d))
        yaw, far = math.radians(view[1]), max(1.0, math.hypot(x, y))
        toward = (
            (x * math.sin(yaw) - y * math.cos(yaw)) / far,
            (x * math.cos(yaw) + y * math.sin(yaw)) / far, math.log2(far / 300),
        )  # fmt: skip
    return best, spots, mates, toward


def struck(history, times, t, i, lasts=0.6, fades=1.5):
    """画面里有没有“刚被打中”的红色箭头：1 有，0 没有，-1 可能正在消失，说不准。"""
    at = lambda m: history[max(0, bisect.bisect_right(times, m) - 1)][1][i]["taken"]
    now = at(t - 0.05)
    if now > at(t - 0.05 - lasts):
        return 1
    return -1 if at(t + 0.05) > at(t - fades) else 0


def astray(u, v, focal, far, full=150.0):
    """开火时准星偏出身体多远：在身上为 0，偏出 full 单位及以上为 1，中间成正比。

    u、v 为人的胸口在画面里的位置（像素），far 为到人的距离；身体按半宽 16、半高 32 算。
    """
    side, up = (max(0.0, abs(p) / focal * far - half) for p, half in ((u, 16), (v, 32)))
    return min(1.0, math.hypot(side, up) / full)


def dance(a, b, foes, full=120.0):
    """看得见对手时横移得多快：垂直于对手方向的速度，0 为不动，full（单位/秒）以上为 1。看不见时为 None。"""
    dt = b["time"] - a["time"]
    if dt <= 0 or not foes:
        return None
    near = min(foes, key=lambda r: math.dist(r["pos"], b["pos"]))
    x, y = (near["pos"][k] - b["pos"][k] for k in (0, 1))
    vx, vy = (b["pos"][k] - a["pos"][k] for k in (0, 1))
    side = abs(vx * y - vy * x) / max(1.0, math.hypot(x, y)) / dt
    return min(1.0, side / full)


def overview(rows, i, start, deadline=DEADLINE):
    """价值网络用的全局状态：自己、队友、对手（近的在前）。策略看不到它。"""
    me = rows[i]
    yaw = math.radians(me["angles"][1])
    out = [me["left"] / LIFE, max(0, me["clip"]) / 27, me["angles"][0] / 45, (rows[0]["time"] - start) / deadline]
    for room, same in ((MATES, True), (FOES, False)):
        others = [j for j in group(rows, i, same) if j != i]
        others.sort(key=lambda j: (rows[j]["out"], math.dist(rows[j]["pos"], me["pos"])))
        for j in (others + [None] * room)[:room]:
            if j is None:
                out += [0.0] * 9
                continue
            r = rows[j]
            x, y, z = (a - b for a, b in zip(r["pos"], me["pos"]))
            turn = math.radians(r["angles"][1]) - yaw
            out += [
                1.0, 1.0 - r["out"], r["left"] / LIFE,
                (x * math.sin(yaw) - y * math.cos(yaw)) / 500, (x * math.cos(yaw) + y * math.sin(yaw)) / 500, z / 200,
                math.sin(turn), math.cos(turn), float(j in me["see"] or j in me["near"]),
            ]  # fmt: skip
    return out


OVERVIEW = 4 + 9 * (MATES + FOES)
