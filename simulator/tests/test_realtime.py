import math
import sys
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "linux"), str(ROOT)]
import numpy as np  # noqa: E402
from duel_env import COUNT_DEGREES, COUNTS, Hands  # noqa: E402
from duel_task import bearing  # noqa: E402
from realtime_env import BANDS, SEEK, SEEK_HOLD, WINDOW, RealtimeDuel, frame_state, moment, spectrum  # noqa: E402

from seek import Memory  # noqa: E402
from sound import Recorder  # noqa: E402
from duel_scene import CRATES, HALL, SIDES, SITES, DuelScene  # noqa: E402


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

    def test_pending_is_what_the_frame_has_not_shown(self):
        hand = Hands.__new__(Hands)
        hand.lock, hand.latency, hand.aims = threading.Lock(), 0.02, [(0.0, False)]
        hand.times, hand.angles = [0.0, 1.0, 1.05], [(0, 0), (1, -2), (1, -5)]
        hand.moves = [(10, 0)]
        right, down = hand.pending(1.04)  # 第一次转动已显示，第二次还没有
        self.assertAlmostEqual(right, 3 + 10 * COUNT_DEGREES)
        self.assertAlmostEqual(down, 0)

    def test_drill_sites_face_each_other_on_known_ground(self):
        scene = DuelScene(None, ("a", "b"))
        for site, (xs, ys) in SITES.items():
            for _ in range(100):
                a, b = scene.scatter(site)
                self.assertGreaterEqual(math.dist(a[:2], b[:2]), 170)
                for x, y, _ in (a, b):
                    self.assertTrue(xs[0] <= x <= xs[1] and ys[0] <= y <= ys[1])
                    # 不在箱体内（留出身体半径）
                    self.assertFalse(-1286 < x < -1024 and 1049 < y < 1176)
                see = dict(eye=a[:2], target=b[:2], angles=(0, a[2], 0))
                self.assertAlmostEqual(bearing(see), 0, places=4)

    def test_stash_is_reachable_and_closer_to_its_owner(self):
        scene = DuelScene(None, ("a", "b"))
        for level in (0.0, 0.5, 1.0):
            for _ in range(100):
                pair = scene.stash(level)
                for (x, y, _, gun, ammo), foe in zip(pair, pair[::-1]):
                    for spot in ((x, y), gun, ammo):
                        self.assertTrue(all(a <= v <= b for v, (a, b) in zip(spot, HALL)))
                        self.assertTrue(all(math.dist(spot, c) > 50 for c in CRATES))
                    for item in (gun, ammo):
                        self.assertLess(math.dist((x, y), item), math.dist(foe[:2], item))

    def test_smoothing_keeps_the_angle_and_softens_shaking(self):
        owed, sent = [0.0, 0.0], []
        for k in range(40):
            sent.append(RealtimeDuel.ease(owed, 0, 640 if k == 0 else 0))
        self.assertAlmostEqual(sum(sent) * COUNTS, 640 * COUNTS, delta=2)
        self.assertEqual(sent, sorted(sent, reverse=True))  # 单调衰减，不回摆
        # 微调不会被平滑吃掉：剩余始终不足一个计数。
        owed = [0.0, 0.0]
        for _ in range(50):
            RealtimeDuel.ease(owed, 0, 0.6 / COUNTS)
        for _ in range(10):
            RealtimeDuel.ease(owed, 0, 0)
        self.assertLess(abs(owed[0] * COUNTS), 1)
        owed, shaky = [0.0, 0.0], [640 * (-1) ** k for k in range(60)]
        calm = [RealtimeDuel.ease(owed, 0, x) for x in shaky]
        self.assertLess(np.abs(calm[5:]).mean(), 0.25 * 640)

    def test_short_sound_gap_is_silence_and_long_gap_is_an_error(self):
        ear = Recorder.__new__(Recorder)
        ear.lock, ear.ring, ear.total = threading.Lock(), np.zeros((100, 2), np.float32), 0
        ear.keep(np.full((20, 2), 16384, "<i2").tobytes())
        self.assertTrue((ear.last(10) == 0.5).all())
        ear.stamp -= 1
        self.assertEqual(ear.last(10).shape, (10, 2))
        self.assertFalse(ear.last(10).any())
        ear.stamp -= 20
        with self.assertRaises(RuntimeError):
            ear.last(10)

    def test_keys_depend_on_being_armed(self):
        sent = []
        hand = types.SimpleNamespace(zoom=lambda t: 0.0, set=lambda keys, dx, dy: sent.append(keys))
        env = types.SimpleNamespace(taps=(), hands=[hand], owed=[[0.0, 0.0]], ease=RealtimeDuel.ease)
        for key, armed, k in ((0, False, 0), (0, False, 6), (0, True, 0), (1, True, 0), (1, False, 0)):
            RealtimeDuel.act(env, [[0, 0, 0, key, 1, 0]], k, [armed])
        self.assertEqual(sent, [("interact",), (None,), ("aim", None), ("aim", "attack"), (None,)])

    def test_big_turn_reaches_the_chosen_angle(self):
        sent = []
        hand = types.SimpleNamespace(zoom=lambda t: 0.0, set=lambda keys, dx, dy: sent.append(round(dx * COUNTS)))
        env = types.SimpleNamespace(taps=(), hands=[hand], owed=[[0.0, 0.0]], ease=RealtimeDuel.ease)
        for k in range(SEEK_HOLD):
            RealtimeDuel.act(env, [[0, 1, 0, 3, 0, SEEK.index(-90)]], k)
        self.assertAlmostEqual(sum(sent) * COUNT_DEGREES, -90, delta=1)

    def test_search_stops_on_sight_and_after_one_lap(self):
        mind, lap = Memory(), 0
        while mind.allowed(False)[SEEK.index(90)]:
            mind.note(False, 0.0, 0.0, 0.0, 90)
            lap += 90
            # 转过一次之后不许掉头。
            self.assertFalse(mind.allowed(False)[SEEK.index(-15)])
        self.assertEqual(lap, 360)
        self.assertEqual(mind.allowed(False), [True] + [False] * 6)
        for _ in range(60 * 3 + 1):  # 歇约 3 秒后可以再找
            mind.note(False, 0.0, 0.0, 0.0, 0)
        self.assertTrue(all(mind.allowed(False)))
        self.assertEqual(mind.allowed(True), [True] + [False] * 6)

    def test_spectrum_tells_left_from_right(self):
        tone = np.sin(np.arange(WINDOW) * 0.3)
        diff = spectrum(np.stack((tone, tone * 0.05), 1))[BANDS:]
        self.assertGreater(diff.max(), 0.5)
        self.assertTrue(np.isfinite(spectrum(np.zeros((WINDOW, 2)))).all())

    def test_spawns_slide_from_open_ground_to_container(self):
        scene = DuelScene(None, ("a", "b"))
        for k in range(600):
            h = k / 599
            (x0, y0, a), (x1, y1, b) = scene.spawns(h)
            self.assertEqual((y0, a, b), (y1, 180.0, 0.0))
            self.assertTrue(-1450 < x1 < x0 < -940)
            if y0 < 1160 + 30:  # 与箱子同高度时不能贴进箱体（含出生抖动和身体半径）
                self.assertTrue(x0 - 15 > -1040 + 16 and x1 + 15 < -1270 - 16)
        for got, want in zip(scene.spawns(1.0), SIDES):
            self.assertAlmostEqual(got[0], want[0])


if __name__ == "__main__":
    unittest.main()
