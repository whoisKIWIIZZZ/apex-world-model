import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT)]
from squad_task import ending, foes, outcome, settled  # noqa: E402
from stages import STAGES, WINDOW, Ladder  # noqa: E402


def row(lane, out=False, dealt=0, taken=0):
    return dict(lane=lane, out=out, dealt=dealt, taken=taken, downs=0, see=[], near=[])


class Lanes(unittest.TestCase):
    """三块场地同时 1v1：玩家 k 对 k+3，互不影响。"""

    def setUp(self):
        self.rows = [row(1), row(2), row(3, out=True), row(1, out=True), row(2), row(3)]

    def test_each_lane_settles_alone(self):
        self.assertEqual([settled(self.rows, i) for i in range(6)], [1, 0, -1, -1, 0, 1])
        self.assertEqual(foes(self.rows, 0), [])
        self.assertEqual(foes(self.rows, 1), [4])

    def test_reward_stays_in_lane(self):
        old = [row(k % 3 + 1) for k in range(6)]
        new = [row(k % 3 + 1) for k in range(6)]
        new[0]["dealt"], new[3]["taken"] = 50, 50
        self.assertEqual(outcome(old, new, [True] * 6), [1, 0, 0, -1, 0, 0])

    def test_ending(self):
        got = ending(self.rows)
        self.assertEqual((got[0], got[3], got[2], got[5]), (10, -10, -10, 10))
        self.assertEqual(got[1], -10)


class Steps(unittest.TestCase):
    def test_climbs_only_when_ready(self):
        ladder = Ladder(1)
        for _ in range(WINDOW - 1):
            self.assertFalse(ladder.record(1, [1.0]))
        self.assertTrue(ladder.record(1, [1.0]))
        self.assertEqual(ladder.at, 2)
        self.assertFalse(ladder.record(1, [1.0]))

    def test_never_reviews_shop_class(self):
        import numpy as np

        ladder, rng = Ladder(3), np.random.default_rng(0)
        self.assertEqual({ladder.pick(rng) for _ in range(300)}, {1, 2, 3})
        self.assertFalse(STAGES[0].fight)


def hurt(health=100, shield=50, batteries=1, kits=1, taken=0):
    return dict(health=health, shield=shield, batteries=batteries, kits=kits, taken=taken, dealt=0)


class Healing(unittest.TestCase):
    def test_remedy(self):
        from medic import remedy

        self.assertIsNone(remedy(hurt()))
        self.assertEqual(remedy(hurt(shield=0)), "battery")
        self.assertEqual(remedy(hurt(health=30)), "kit")
        self.assertIsNone(remedy(hurt(health=30, shield=0, batteries=0, kits=0)))

    def test_one_battery(self):
        """按一次键、坚持到数量减少，然后把补回的护盾记作收益。"""
        from medic import Medic, Patient

        medic = Medic()
        medic.decide = lambda state: True
        p = Patient(medic)
        keys = [p.tick(hurt(shield=0), False, t / 2) for t in range(10)]
        self.assertEqual(keys, ["battery"] + [None] * 9)
        self.assertIsNone(p.tick(hurt(batteries=0), False, 5.5))
        self.assertEqual((p.used, p.kind), (1, None))
        self.assertEqual(medic.memory[-1][2], 1.0)
        self.assertEqual(medic.memory[-1][4], 0.0)

    def test_damage_is_not_healing(self):
        from medic import Medic, Patient

        medic = Medic()
        p = Patient(medic)
        p.tick(hurt(health=50), False, 0)
        p.tick(hurt(health=30, taken=20), False, 0.5)
        self.assertAlmostEqual(medic.memory[-1][2], -0.4)

    def test_learns_to_finish(self):
        """打完约 11 步之后才有收益，也要学得会。"""
        from medic import Medic, Patient

        medic = Medic()
        for _ in range(60):
            p, r, n = Patient(medic), hurt(shield=0, kits=0), 0
            for t in range(36):
                p.tick(r, False, t / 2)
                n = n + 1 if p.kind else 0
                if n >= 11:
                    r = hurt(batteries=0, kits=0)
            p.close(0.0)
            medic.learn(40)
        self.assertEqual(medic.table()["没盾没人"], "打药")


class Ranges(unittest.TestCase):
    def test_every_gun_has_a_kind(self):
        from shop import NAMES
        from stages import KIND

        self.assertEqual(set(NAMES), set(KIND))

    def test_moves_out_and_back(self):
        from stages import Reach

        reach = Reach()
        self.assertEqual(reach.top("狙击枪"), 250)
        for _ in range(6 * 8):
            reach.record("狙击枪", 1)
        self.assertAlmostEqual(reach.top("狙击枪"), 3000)
        for _ in range(8):
            reach.record("狙击枪", 0)
        self.assertLess(reach.top("狙击枪"), 2100)
        self.assertEqual(reach.top("霰弹枪"), 250)

    def test_lanes_cannot_see_each_other(self):
        import random

        sys.path.insert(0, str(ROOT / "r5r"))
        from stage_env import Arena

        arena = Arena.__new__(Arena)
        arena.rng = random.Random(3)
        arena.load()
        where = {tuple(p): k for k, p in reversed(list(enumerate(arena.spots)))}
        for wants in ([200, 300, 250], [450, 900, 1900], [2000, 2000, 400], [2900, 1000, 1000], [2900, 2900, 2900]):
            lanes = arena.lanes_at(wants)
            far = [[where[p] for p in ends] for ends in lanes if all(p in where for p in ends)]
            for a in far:
                for b in far:
                    if a is not b:
                        self.assertFalse({(min(i, j), max(i, j)) for i in a for j in b} & arena.sees)

    def test_zoom_turn_is_continuous(self):
        sys.path.insert(0, str(ROOT / "linux"))
        from duel_env import turn_scale

        self.assertAlmostEqual(turn_scale(1), turn_scale(1 + 1e-9), 5)
        self.assertEqual(turn_scale(0), 1)


class Shopping(unittest.TestCase):
    def test_orders_by_name(self):
        from orders import GOODS, named
        from shop import GUNS

        self.assertEqual([g[:4] for g in GOODS[: len(GUNS)]], GUNS)
        name = lambda text: GOODS[named(text)][5]
        self.assertEqual([name(x) for x in ("buy L-STAR", "来把和平捍卫者", "R99冲锋枪", "买个狙", "charge rifle", "自动手枪")], ["lstar", "peacekeeper", "r99", "longbow", "charge rifle", "re45"])
        self.assertIsNone(named("revolting"))

    def test_gear_fits_the_budget(self):
        from shop import GEAR, PRICES, Shopper

        shop = Shopper()
        for m in (0, 900, 1700, 3000, 7000):
            for g, e in shop.choose([m] * 50, heal=True):
                spent = PRICES[g] if PRICES[g] <= m else 0
                self.assertLessEqual(spent + 1000 * len(GEAR[e]), m)
            self.assertEqual({int(e) for _, e in shop.choose([m] * 50)}, {0})


if __name__ == "__main__":
    unittest.main()
