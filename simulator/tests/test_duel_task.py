import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "rl"))
from duel_task import finished, label, outcome, winner  # noqa: E402


def state(**kw):
    return dict(dict(time=0.0, alive=True, lost=-1.0, taken=0.0, visible=False, clip=30), **kw)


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
        self.assertEqual(outcome(now, now, False, seen), [1, 0])
        self.assertEqual(outcome(now, now, False, seen), [0, 0])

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
