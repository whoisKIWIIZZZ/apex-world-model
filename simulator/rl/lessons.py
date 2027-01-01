"""新手教程：从站着瞄准到捡枪对战，一课一课解锁。只依赖标准库。

每课只新增一项能力。最近 WINDOW 回合的得分均值达到 bar 才解锁下一课；
之后仍有 REVIEW 比例的回合抽查学过的课，防止学新忘旧。
"""

from collections import deque
from dataclasses import dataclass

WINDOW, REVIEW = 20, 0.25
QUICK = 1.5  # 转身课：这么多秒内稳定面对对手算合格


@dataclass(frozen=True)
class Lesson:
    name: str
    bar: float  # 合格线
    still: bool = False  # 双方不能移动
    spread: tuple = (0.0, 15.0)  # 出生朝向偏离对手的角度
    sites: bool = False  # 在三块练习场地随机出生
    box: bool = False  # 蓝箱，遮挡程度随 level 变化
    loot: bool = False  # 空手出生，难度随 stash 变化


LESSONS = (
    Lesson("站着瞄准", 0.8, still=True),
    Lesson("站着找准", 0.8, still=True, spread=(0.0, 60.0), sites=True),
    Lesson("走动对枪", 0.7, spread=(0.0, 30.0), sites=True),
    Lesson("转身找人", 0.8, spread=(90.0, 180.0), sites=True),
    Lesson("隔箱对枪", 0.8, box=True, spread=(0.0, 60.0)),
    Lesson("捡枪再打", 0.8, loot=True),
)


def score(lesson, decided, faced, level, stash):
    """一回合的得分，0–1。"""
    if lesson.loot:
        return float(stash >= 0.6)
    if lesson.box:
        return float(level >= 0.9)
    if lesson.spread[0] >= 90:
        return sum(t is not None and t <= QUICK for t in faced) / len(faced)
    return float(decided)


class Course:
    def __init__(self, start=0):
        self.at = start
        self.recent = deque(maxlen=WINDOW)

    def pick(self, rng):
        """这一回合上哪一课：多数是当前课，少数复习。"""
        if self.at and rng.random() < REVIEW:
            return int(rng.integers(self.at))
        return self.at

    def record(self, index, value):
        """记录得分；通过当前课时返回 True 并进入下一课。复习回合不计入。"""
        if index != self.at:
            return False
        self.recent.append(value)
        full = len(self.recent) == WINDOW
        if not full or self.mean < LESSONS[self.at].bar or self.at + 1 == len(LESSONS):
            return False
        self.at += 1
        self.recent.clear()
        return True

    @property
    def mean(self):
        return sum(self.recent) / max(1, len(self.recent))
