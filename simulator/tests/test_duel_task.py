import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "rl"))
from duel_task import STEADY, bearing, ending, facing, finished, goods, label, looted, outcome, winner  # noqa: E402


def state(**kw):
    return dict(dict(time=0.0, alive=True, lost=-1.0, taken=0.0, visible=False, clip=30, angles=(0, 0, 0), eye=(0, 0, 0), target=(100, 0, 0)), **kw)


class DuelTaskTest(unittest.TestCase):
    def test_winner_is_the_one_who_lost_later(self):
        self.assertIsNone(winner([state(), state()]))
        self.assertEqual(winner([state(lost=3.0), state()]), 1)
        self.assertEqual(winner([state(), state(lost=3.0)]), 0)
        self.assertEqual(winner([state(lost=3.0), state(lost=2.0)]), 0)

    def test_rewards(self):
        seen = [True, True]
        r = outcome([state(), state()], [state(), state(taken=50.0)], False, seen)
        self.assertEqual(r, [1, -1])
        r = outcome([state(), state()], [state(), state(lost=1.0)], True, seen)
        self.assertEqual(r, [10, -10])
        r = outcome([state(), state()], [state(), state()], True, seen)
        self.assertEqual(r, [-10, -10])
        seen = [False, True]
        now = [state(visible=True), state(visible=True)]
        for _ in range(STEADY - 1):
            self.assertEqual(outcome(now, now, False, seen), [0, 0])
        self.assertEqual(outcome(now, now, False, seen), [1, 0])
        self.assertEqual(outcome(now, now, False, seen), [0, 0])

    def test_looting(self):
        far = state(stage=0, there=True, clear=True, item=(200, 0, -60), pos=(0, 0, 0))
        near, got = dict(far, pos=(100, 0, 0)), dict(far, stage=1, item=(0, 300, -60))
        self.assertEqual(looted([far, far], [near, got]), [1.0, 2.0])
        u, v, shown, stage = goods(far, 100)
        self.assertAlmostEqual(u, 0)
        self.assertAlmostEqual(v, 100 * 56 / 200)
        self.assertTrue(shown)
        self.assertEqual(stage, 0)
        self.assertEqual(goods(dict(far, stage=2), 100), (0.0, 0.0, False, 2))
        # 缺子弹时弹匣是空的，扳机标签是换弹，但物品照样要找。
        self.assertTrue(goods(dict(far, stage=1, clip=0), 100)[2])

    def test_timeout_is_graded_by_damage(self):
        near, one = ending([state(taken=10.0), state(taken=199.0)], 200)
        self.assertGreater(near, -0.1)
        self.assertAlmostEqual(one, -9.5)
        self.assertEqual(ending([state(lost=1.0, taken=200.0), state(taken=190.0)], 200), [-10, 10])

    def test_facing_needs_sight_and_direction(self):
        self.assertAlmostEqual(bearing(state(target=(0, -100, 0))), 90)  # yaw 0 时 −y 在右侧
        self.assertTrue(facing(state(visible=True)))
        self.assertFalse(facing(state(visible=True, angles=(0, 180, 0))))
        self.assertFalse(facing(state()))

    def test_finished(self):
        self.assertFalse(finished(0.0, [state(time=1.0), state()], 5))
        self.assertTrue(finished(0.0, [state(time=12.0), state()], 5))
        self.assertTrue(finished(0.0, [state(), state(lost=1.0)], 5))

    def test_label_geometry(self):
        s = dict(target=(100, 0, -40), eye=(0, 0, 0), angles=(0, 0, 0), visible=True, clip=5)
        u, v, shown, key = label(s, 90)
        self.assertTrue(math.isclose(u, 0, abs_tol=1e-6) and math.isclose(v, 0, abs_tol=1e-6))
        self.assertEqual((shown, key), (True, 1))
        # 视角左转（yaw 增大）后，目标应出现在画面右侧。
        self.assertGreater(label(dict(s, angles=(0, 20, 0)), 90)[0], 0)
        self.assertEqual(label(dict(s, visible=False), 90)[2:], (False, 0))
        self.assertEqual(label(dict(s, clip=0), 90)[3], 2)


if __name__ == "__main__":
    unittest.main()
