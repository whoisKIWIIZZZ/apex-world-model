"""R5Reloaded 上的分阶段课程：先会买枪，再练瞄准、走动、转身，再合起来打，最后整图 3v3。只依赖标准库。"""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    goal: float  # 最近 WINDOW 个成绩的平均值达到它就解锁下一阶段
    each: int = 1  # 每队人数；1 表示三块场地同时各打一场 1v1
    still: bool = False  # 不许移动
    gap: tuple = (180.0, 320.0)  # 两队相距
    spread: tuple = (0.0, 20.0)  # 出生朝向偏离对手的角度范围
    deadline: float = 8.0
    shop: bool = False  # 开打前先自己买枪
    fight: bool = True
    wide: bool = False  # 从两端出生点开始，要先找到人
    grade: str = "decided"
    heal: bool = False  # 有药可用；fight 为假时是单独练打药


STAGES = (
    Stage("买枪", 0.95, shop=True, fight=False, grade="bought"),
    Stage("站着瞄准", 0.8, still=True),
    Stage("走动对枪", 0.7, gap=(200.0, 440.0), spread=(0.0, 30.0), deadline=10.0),
    Stage("转身找人", 0.8, gap=(200.0, 440.0), spread=(60.0, 180.0), deadline=10.0, grade="faced"),
    Stage("受伤打药", 0.9, fight=False, deadline=16.0, heal=True, grade="healed"),
    Stage("买枪对枪", 0.7, gap=(200.0, 440.0), spread=(0.0, 90.0), deadline=14.0, shop=True, heal=True),
    Stage("3v3 空地", 0.7, each=3, gap=(380.0, 600.0), spread=(0.0, 60.0), deadline=25.0, heal=True),
    Stage("3v3 整图", 2.0, each=3, spread=(0.0, 0.0), deadline=45.0, shop=True, wide=True, heal=True),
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
