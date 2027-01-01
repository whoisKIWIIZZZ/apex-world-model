import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "rl"))
from human_labels import KEYS, MOVES, Person  # noqa: E402


def person(**change):
    """每秒向北（y）走 180，视角朝 yaw。"""
    rows = []
    for k in range(60):
        t = k * 0.05
        s = dict(time=t, angles=(0.0, 90.0, 0.0), pos=(0.0, 180 * t, 0.0), eye=(0.0, 180 * t, 60.0), clip=27, zoom=0.0)
        s.update({n: f(t) for n, f in change.items()})
        rows.append(s)
    return Person(rows)


class LabelTest(unittest.TestCase):
    def test_direction_is_relative_to_view(self):
        self.assertEqual(person().move(1), MOVES[("forward",)])
        self.assertEqual(person(angles=lambda t: (0, 0, 0)).move(1), MOVES[("left",)])
        self.assertEqual(person(angles=lambda t: (0, 180, 0)).move(1), MOVES[("right",)])

    def test_turning_right_is_positive_across_the_wrap(self):
        right, down = person(angles=lambda t: (6 * t, (-170 - 60 * t + 180) % 360 - 180, 0)).turn(1)
        self.assertAlmostEqual(right, 1.0, 3)
        self.assertAlmostEqual(down, 0.1, 3)

    def test_keys_come_from_the_magazine(self):
        clip = lambda t: 27 if t < 0.5 else 20 if t < 2.5 else 27
        p = person(clip=clip)
        self.assertEqual(p.key(0.45), KEYS["attack"])
        self.assertEqual(p.key(0.8), KEYS["reload"])
        self.assertEqual(p.key(2.0), KEYS[None])


if __name__ == "__main__":
    unittest.main()
