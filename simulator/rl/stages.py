"""R5Reloaded 上的分阶段课程：先会买枪，再练瞄准、走动、转身，再合起来打，最后整图 3v3。只依赖标准库。"""

from collections import deque
from dataclasses import dataclass

# 枪的种类：最远练到多远；开镜画面相当于一倍镜的多少倍（实测放大 1.27 和 2.46 倍）、到位用时
FAR = 1.46 / 0.27
KINDS = {
    "霰弹枪": (450, 1.0, 0.25, ("shotgun_pistol", "shotgun", "mastiff", "energy_shotgun")),
    "手枪冲锋枪": (1000, 1.0, 0.25, ("semipistol", "autopistol", "wingman", "alternator_smg", "volt_smg", "r97", "pdw")),
    "步枪机枪": (2000, FAR, 0.33, ("energy_ar", "lstar", "hemlok", "vinson", "rspn101", "esaw", "lmg")),
    "狙击枪": (3000, FAR, 0.33, ("dmr", "defender")),
}
KIND = {"mp_weapon_" + g: k for k, v in KINDS.items() for g in v[3]}
NEAREST, START = 180.0, 250.0


def scope(gun):
    """(倍率, 到位用时, 开镜时是否禁止冲刺)。狙击枪开镜时冲刺键会切换倍率。"""
    _, power, rise, _ = KINDS[KIND[gun]]
    return power, rise, KIND[gun] == "狙击枪"


def zooms(gun):
    """开镜有没有用。四把霰弹枪腰射和开镜的散布完全相同，开镜只会变慢。"""
    return KIND.get(gun) != "霰弹枪"


class Reach:
    """每类枪目前练到多远。在最远一段八场里有六成分出胜负就再拉远一档（八成五拉远两档），不到两成半就拉近一档。"""

    STEP, GAMES = 1 / 6, 8

    def __init__(self):
        self.level = dict.fromkeys(KINDS, 0.0)
        self.games = {k: deque(maxlen=self.GAMES) for k in KINDS}

    def top(self, kind):
        return START * (KINDS[kind][0] / START) ** self.level[kind]

    def draw(self, rng):
        """rng 为 random.Random。返回 (种类, 距离, 是否在最远一段)。"""
        kind, edge = rng.choice(list(KINDS)), rng.random() < 0.7
        top = self.top(kind)
        return kind, rng.uniform(*((0.7 * top, top) if edge else (NEAREST, max(NEAREST, 0.7 * top)))), edge

    def record(self, kind, decided):
        games = self.games[kind]
        games.append(decided)
        if len(games) == self.GAMES:
            mean = sum(games) / self.GAMES
            step = 2 * self.STEP if mean >= 0.85 else self.STEP if mean >= 0.6 else -self.STEP if mean < 0.25 else 0
            if step:
                self.level[kind] = min(1.0, max(0.0, self.level[kind] + step))
                games.clear()

    def mean(self):
        return sum(self.level.values()) / len(self.level)


class Trek:
    """整图阶段两队相隔多远（路程）。八回合里有六成打起来就拉远一档，不到两成半就拉近；最远时一半回合从两端出生。"""

    NEAR, FAR, STEP, GAMES = 700.0, 7900.0, 0.1, 8

    def __init__(self, level=0.0):
        self.level, self.games = level, deque(maxlen=self.GAMES)

    def far(self):
        return self.NEAR * (self.FAR / self.NEAR) ** self.level

    def draw(self, rng):
        """rng 为 numpy 生成器。None 表示从两端出生。"""
        if self.level >= 1 and rng.random() < 0.5:
            return None
        return self.far() * (1.0 if rng.random() < 0.7 else float(rng.uniform(0.4, 1.0)) if self.level > 0.3 else 1.0)

    def record(self, met):
        self.games.append(met)
        if len(self.games) == self.GAMES:
            mean = sum(self.games) / self.GAMES
            step = self.STEP if mean >= 0.6 else -self.STEP if mean < 0.25 else 0
            if step:
                self.level = round(min(1.0, max(0.0, self.level + step)), 2)
                self.games.clear()


@dataclass(frozen=True)
class Stage:
    name: str
    goal: float  # 最近 WINDOW 个成绩的平均值达到它就解锁下一阶段
    sway: float = 0.0  # 这么多成的回合由程序安排横移，只练瞄准；其余自己走
    each: int = 1  # 每队人数；1 表示三块场地同时各打一场 1v1
    still: bool = False  # 不许移动
    gap: tuple = (180.0, 320.0)  # 两队相距
    spread: tuple = (0.0, 20.0)  # 出生朝向偏离对手的角度范围
    deadline: float = 8.0
    shop: bool = False  # 开打前先自己买枪
    fight: bool = True
    wide: bool = False  # 从两端出生点开始，要先找到人
    grade: str = "decided"
    far: bool = False  # 每块场地随机一类枪，距离由近到远（见 Reach）
    guns: bool = False  # 没有自己买枪时随机发枪，否则都用 R99
    heal: bool = False  # 有药可用；fight 为假时是单独练打药


STAGES = (
    Stage("买枪", 0.95, shop=True, fight=False, grade="bought"),
    Stage("站着瞄准", 0.8, still=True),
    Stage("走动对枪", 0.7, gap=(200.0, 440.0), spread=(0.0, 30.0), deadline=10.0),
    Stage("横移对枪", 0.55, gap=(200.0, 320.0), spread=(0.0, 15.0), deadline=12.0, grade="dance", sway=0.5),
    Stage("换枪换距离", 0.75, spread=(0.0, 30.0), deadline=14.0, far=True, guns=True, grade="reach"),
    Stage("转身找人", 0.8, gap=(200.0, 440.0), spread=(60.0, 180.0), deadline=10.0, guns=True, grade="faced"),
    Stage("受伤打药", 0.9, fight=False, deadline=18.0, heal=True, grade="healed"),
    Stage("买枪对枪", 0.7, gap=(200.0, 440.0), spread=(0.0, 90.0), deadline=14.0, shop=True, guns=True, heal=True),
    Stage("3v3 空地", 0.7, each=3, gap=(380.0, 600.0), spread=(0.0, 60.0), deadline=25.0, guns=True, heal=True),
    Stage("3v3 整图", 2.0, each=3, spread=(0.0, 0.0), deadline=45.0, shop=True, guns=True, wide=True, heal=True),
)
WINDOW = 60  # 1v1 每回合记 3 个成绩（转身记 6 个）
REVIEW = 0.2  # 复习旧阶段的回合比例


class Ladder:
    """当前阶段、各阶段最近成绩。平均达标就升，复习不会降级。"""

    def __init__(self, at=0):
        self.at = at
        self.marks = [deque(maxlen=WINDOW) for _ in STAGES]

    def pick(self, rng):
        """rng 为 numpy 生成器。复习只在有对枪的旧阶段里选。"""
        old = [k for k in range(self.at) if STAGES[k].fight]
        return int(rng.choice(old)) if old and rng.random() < REVIEW else self.at

    def mean(self, k=None):
        marks = self.marks[self.at if k is None else k]
        return sum(marks) / len(marks) if marks else 0.0

    def record(self, k, grades):
        """记入成绩；当前阶段达标时升级并返回 True。"""
        self.marks[k].extend(grades)
        ready = len(self.marks[k]) == WINDOW and self.mean(k) >= STAGES[k].goal
        if k != self.at or not ready or self.at == len(STAGES) - 1:
            return False
        self.at += 1
        return True
