"""多人小队对战的标签、奖励和全局状态。只依赖标准库。

一份读数是按玩家排列的列表，前一半是甲队；字段见 linux/squads.py 的 read。
"""

import bisect
import math

from duel_task import label

LIFE = 200.0
DEADLINE = 20.0
SHARE = 0.7  # 奖励里全队平均所占比例，其余是个人的
STEADY = 10
AHEAD = 0.05  # 自己的位置由客户端预测，比服务端记录早约一个时钟
MATES, FOES = 2, 3  # 全局状态按 3v3 留位置，人少时补零


def side(i, count):
    return i * 2 // count


def foes(rows, i):
    n = len(rows)
    return [j for j in range(n) if side(j, n) != side(i, n) and not rows[j]["out"]]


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
    size, out = n // 2, []
    for i in range(n):
        s = side(i, n) * size
        r = SHARE * sum(own[s : s + size]) / size + (1 - SHARE) * own[i]
        if seen[i] is not True:
            seen[i] = seen[i] + 1 if facing(new, i) else 0
            if seen[i] >= STEADY:
                seen[i] = True
                r += 1
        out.append(r)
    return out


def ending(rows):
    """胜 +10、负 −10；超时按全队造成的伤害计，与双人版相同。"""
    n, best = len(rows), winner(rows)
    if best is not None:
        return [10.0 if side(i, n) == best else -10.0 for i in range(n)]
    size = n // 2
    dealt = [sum(r["dealt"] for r in rows[s * size : (s + 1) * size]) for s in (0, 1)]
    return [-10 * (1 - min(1.0, dealt[side(i, n)] / (LIFE * size))) for i in range(n)]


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
        return label(dict(target=rows[j]["pos"], eye=eye, view=view, angles=view, visible=visible, clip=me["clip"]), focal, scale)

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


def overview(rows, i, start, deadline=DEADLINE):
    """价值网络用的全局状态：自己、队友、对手（近的在前）。策略看不到它。"""
    n, me = len(rows), rows[i]
    yaw = math.radians(me["angles"][1])
    out = [me["left"] / LIFE, max(0, me["clip"]) / 27, me["angles"][0] / 45, (rows[0]["time"] - start) / deadline]
    for room, same in ((MATES, True), (FOES, False)):
        others = [j for j in range(n) if j != i and (side(j, n) == side(i, n)) == same]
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
