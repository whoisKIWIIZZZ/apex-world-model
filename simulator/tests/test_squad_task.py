import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))
import squad_task as q


def man(x, y, yaw=0.0, **more):
    row = dict(time=1.0, pos=[x, y, 0.0], eye=[x, y, 60.0], angles=[0.0, yaw, 0.0], left=200, out=False, dealt=0.0, taken=0.0, downs=0, see=[], near=[], clip=27)
    return {**row, **more}


class SquadTask(unittest.TestCase):
    def test_team_reward_is_shared_and_zero_sum(self):
        old = [man(0, 0), man(0, 50), man(300, 0, 180), man(300, 50, 180)]
        new = [dict(r) for r in old]
        new[0]["dealt"] = 100.0
        new[2]["taken"] = 100.0
        got = q.outcome(old, new, [True] * 4)
        self.assertAlmostEqual(sum(got), 0)
        self.assertGreater(got[0], got[1])
        self.assertGreater(got[1], 0)  # 队友也得分

    def test_teammate_is_never_the_target(self):
        rows = [man(0, 0, near=[1]), man(200, 0), man(300, 150, 180), man(300, 200, 180)]
        history = [(0.0, rows), (1.0, rows)]
        best, spots, mates, toward = q.aims(history, [0.0, 1.0], 0.5, 0, (0.0, 0.0), 160, 2)
        self.assertFalse(best[2])
        self.assertEqual(len(mates), 1)
        self.assertLess(toward[0], 0)  # 最近的对手在左边（y 正方向）
        rows[0]["see"] = [2, 3]
        best, spots, _, _ = q.aims(history, [0.0, 1.0], 0.5, 0, (0.0, 0.0), 160, 2)
        self.assertTrue(best[2])
        self.assertEqual(len(spots), 15)
        self.assertEqual([spots[k] for k in (2, 5, 8, 11, 14)], [1, 1, 0, 1, 0])
        self.assertAlmostEqual(best[0], -160 * 150 / 300, places=3)  # 选离中心近的 2 号

    def test_round_result(self):
        rows = [man(0, 0), man(0, 50, out=True), man(300, 0, out=True), man(300, 50, out=True)]
        self.assertEqual(q.winner(rows), 0)
        self.assertEqual(q.ending(rows), [10, 10, -10, -10])
        rows[2]["out"] = False
        self.assertIsNone(q.winner(rows))
        self.assertFalse(q.finished(0.0, rows))
        self.assertTrue(q.finished(0.0, [dict(r, time=30.0) for r in rows]))

    def test_overview_has_fixed_size(self):
        for n in (2, 4, 6):
            rows = [man(100 * i, 10 * i) for i in range(n)]
            self.assertEqual(len(q.overview(rows, 0, 0.0)), q.OVERVIEW)
        me = [man(0, 0, 90.0), man(0, 500, 0.0)]  # 对手在正前方
        foe = q.overview(me, 0, 0.0)[4 + 9 * q.MATES :]
        self.assertAlmostEqual(foe[4], 1.0)
        self.assertAlmostEqual(foe[3], 0.0)


if __name__ == "__main__":
    unittest.main()
