import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "linux"), str(ROOT)]
import numpy as np  # noqa: E402
from duel_env import Hands  # noqa: E402
from realtime_env import BANDS, WINDOW, frame_state, moment, spectrum  # noqa: E402

from duel_scene import DuelScene  # noqa: E402


class RealtimeTest(unittest.TestCase):
    def setUp(self):
        row = lambda x: [dict(target=[x, 0, 0], eye=[0, x, 0], visible=x > 0)]
        self.history = [(0.0, row(0)), (1.0, row(10)), (2.0, row(30))]

    def test_interpolates_and_clamps(self):
        x = lambda t: moment(self.history, t, 0)["target"][0]
        self.assertEqual([x(t) for t in (-1, 0.5, 1.5, 9)], [0, 5, 20, 30])

    def test_eye_is_read_ahead(self):
        s = frame_state(self.history, 1.0, 0, (1, 2))
        self.assertAlmostEqual(s["target"][0], 10)
        self.assertAlmostEqual(s["eye"][1], 11)
        self.assertEqual(s["view"], (1, 2))

    def test_zoom_follows_aim_key(self):
        hand = Hands.__new__(Hands)
        hand.latency, hand.aims = 0.0, [(0.0, False), (1.0, True), (2.0, False)]
        for t, z in ((0.5, 0), (1.125, 0.5), (1.9, 1), (2.125, 0.5), (3, 0)):
            self.assertAlmostEqual(hand.zoom(t), z)

    def test_spectrum_tells_left_from_right(self):
        tone = np.sin(np.arange(WINDOW) * 0.3)
        diff = spectrum(np.stack((tone, tone * 0.05), 1))[BANDS:]
        self.assertGreater(diff.max(), 0.5)
        self.assertTrue(np.isfinite(spectrum(np.zeros((WINDOW, 2)))).all())

    def test_near_spawns_stay_on_open_ground(self):
        scene = DuelScene(None, ("a", "b"))
        for _ in range(200):
            (x0, y, a), (x1, _, b) = scene.spawns(True)
            self.assertTrue(-1450 < x1 < x0 < -950 and 180 <= x0 - x1 <= 340)
            self.assertEqual((a, b), (180.0, 0.0))


if __name__ == "__main__":
    unittest.main()
