import math
import random
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "r5r"), str(ROOT / "linux"), str(ROOT)]
from kick import Kick  # noqa: E402
from squad_task import aims, astray, dance, ending, foes, outcome, settled, struck  # noqa: E402
from stages import STAGES, WINDOW, Ladder, zooms  # noqa: E402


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


class Ledge(unittest.TestCase):
    def test_pairs_never_straddle_the_ledge(self):
        from stage_env import PADS, Arena, split

        arena = Arena.__new__(Arena)
        arena.rng, arena.lanes, put = random.Random(3), [0] * 6, {}
        arena.load()
        arena.put = lambda i, lane, x, y, z, yaw, gun=None: put.__setitem__(i, (x, y))
        pad = lambda p: min(range(len(PADS)), key=lambda k: math.dist(p[:2], PADS[k][:2]))
        for _ in range(400):
            arena.deal(STAGES[5], ["g"] * 6)
            for k in range(3):
                self.assertFalse(split(pad(put[k]), (put[k], put[k + 3])))
            for a, b in arena.lanes_at([220, 260, 300]):
                self.assertFalse(split(pad(a), (a, b)))


class Recoil(unittest.TestCase):
    def test_reads_camera_offset_from_client_log(self):
        now, mono = time.time(), time.monotonic()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "a").mkdir()
            stamp = lambda t: datetime.fromtimestamp(now + t).isoformat(sep=" ", timespec="milliseconds")
            (Path(folder) / "a" / "script.log").write_text(
                f"[{stamp(0)}] [1.0] Script(C):RV2|0|0\n[{stamp(0.1)}] [1.1] Script(C):RV2|-4.0|1.0\n[{stamp(0.2)}] [1.2] Script(C):RV2|-1e-05"
            )
            new = Path(folder) / "a" / "script.log"
            text = new.read_text()
            new.write_text(old := f"[{stamp(9)}] [1.0] Script(C):RV2|50|50\n")
            kick = Kick(folder, 2)
            new.write_text(old + text)
            kick.poll()
        pitch, yaw = kick(1, mono + 0.05 + 0.04)
        self.assertAlmostEqual(pitch, -2.0, delta=0.15)
        self.assertAlmostEqual(yaw, 0.5, delta=0.05)
        self.assertEqual(kick(0, mono), (0.0, 0.0))
        self.assertEqual(len(kick.times[1]), 2)  # 没写完的行留到下次

    def test_survives_log_rotation(self):
        """日志写满改名后，旧文件的尾巴和新文件都要读到。"""
        line = lambda t, v: f"[{datetime.fromtimestamp(time.time() + t).isoformat(sep=' ', timespec='milliseconds')}] [1.0] Script(C):RV1|{v}|0\n"
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "a" / "script.log"
            log.parent.mkdir()
            log.write_text("x" * 5000 + "\n")
            kick = Kick(folder, 1)
            for n in range(1, 4):
                with log.open("a") as f:
                    f.write(line(n, -n))
                if n < 3:
                    log.rename(log.with_name(f"script.{n}.log"))
                    log.write_text(line(n + 0.5, -n - 0.5))
                kick.poll()
        self.assertEqual([m[0] for m in kick.moves[0]], [-1.0, -1.5, -2.0, -2.5, -3.0])

    def test_recoil_and_crouching_move_the_label_down(self):
        def rows(up):
            base = dict(row(1), angles=[0.0, 0.0], clip=5, left=150)
            me = dict(base, pos=[0.0, 0.0, 0.0], eye=[0.0, 0.0, 60.0], see=[1])
            return [me, dict(base, pos=[400.0, 0.0, 0.0], eye=[400.0, 0.0, up])]

        v = lambda up, pitch: aims([(0.0, rows(up)), (1.0, rows(up))], [0.0, 1.0], 0.5, 0, (pitch, 0.0), 183.5, 2)[0][1]
        self.assertGreater(v(32.0, 0.0), v(60.0, 0.0))  # 画面里向下为正
        self.assertGreater(v(60.0, -8.0), v(60.0, 0.0) + 20)

    def test_shotguns_gain_nothing_from_scopes(self):
        self.assertFalse(zooms("mp_weapon_mastiff"))
        self.assertTrue(zooms("mp_weapon_r97"))


class Ahead(unittest.TestCase):
    def test_lead_follows_target_not_own_turning(self):
        from seek import Lead

        lead = Lead()
        for k in range(6):  # 自己左转 2°/帧，对手以 30°/秒 向右移动
            view = 2.0 * k
            lead.note(True, k / 30, view, view + k * 1.0)
        self.assertAlmostEqual(lead.rate(), 30, delta=0.1)
        lead.note(False, 0.3, 0, 0)
        self.assertEqual(lead.rate(), 0)


class Body(unittest.TestCase):
    def test_only_sideways_speed_counts(self):
        at = lambda t, x, y: dict(time=t, pos=[x, y, 0.0])
        foe = [at(0.0, 400.0, 0.0)]
        self.assertAlmostEqual(dance(at(0.0, 0.0, 0.0), at(0.1, 0.0, 6.0), foe), 0.5, delta=0.01)
        self.assertAlmostEqual(dance(at(0.0, 0.0, 0.0), at(0.1, 20.0, 0.0), foe), 0.0)
        self.assertIsNone(dance(at(0.0, 0.0, 0.0), at(0.1, 0.0, 6.0), []))

    def test_misses_cost_in_proportion(self):
        self.assertEqual(astray(5, 5, 183.5, 400), 0)  # 在身上
        near, wide = astray(20, 0, 183.5, 400), astray(33, 0, 183.5, 400)
        self.assertGreater(near, 0)
        self.assertGreater(wide, 1.5 * near)
        self.assertEqual(astray(180, 0, 183.5, 400), 1)

    def test_struck_fades(self):
        times = [k / 10 for k in range(40)]
        history = [(t, [dict(taken=30 if t >= 1.0 else 0)]) for t in times]
        got = [struck(history, times, t, 0) for t in (0.5, 1.3, 2.0, 3.5)]
        self.assertEqual(got, [0, 1, -1, 0])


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


class Talking(unittest.TestCase):
    def rows(self):
        who = lambda x, y, out=False: dict(pos=[x, y, 0.0], out=out, left=150)
        return [who(0, 0), who(100, 0), who(0, 300), who(400, 300)]

    def test_ping_is_seen_from_the_readers_side(self):
        from talk import Board

        board, rows = Board(4), self.rows()
        board.spot(1, rows, [3], 45.0, 10.0)  # 1 号在 (100, 0)，敌人在 (400, 300)，正好 45°
        self.assertEqual(board.pings[1][:2], (400, 300))
        got = board.read(0, [1], rows, 0.0, 10.0)  # 0 号面朝 +x，左边是 +y
        self.assertEqual(len(got), 2)
        self.assertAlmostEqual(got[0][4], 0.2)  # 队友在正前方 100
        self.assertAlmostEqual(got[0][7], -0.6)  # 敌人在左前方
        self.assertAlmostEqual(got[0][8], 0.8)
        self.assertEqual(sum(got[1]), 0)

    def test_silent_until_taught_and_without_mates(self):
        import torch
        from talk import FACTS, MATES, SLOT, Talk

        talk, facts, slots = Talk(16, 7), torch.rand(5, MATES, FACTS), torch.rand(5, MATES, SLOT)
        self.assertEqual(talk.read(facts, slots, torch.ones(5, 1)).abs().max().item(), 0)
        torch.nn.init.ones_(talk.out.weight)
        facts[:, :, 0] = 0
        self.assertEqual(talk.read(facts, slots, torch.ones(5, 1)).abs().max().item(), 0)

    def test_learns_a_word_nobody_defined(self):
        """写的人看到 0 或 1，读的人只看便签也要猜对：说明梯度能从读的人传回写的人。"""
        import torch
        from talk import FACTS, MATES, Talk

        torch.manual_seed(0)
        talk, facts = Talk(8, 2), torch.zeros(64, MATES, FACTS)
        facts[:, 0, 0] = 1
        tune = torch.optim.Adam(talk.parameters(), 3e-3)
        for _ in range(200):
            secret = torch.randint(2, (64,))
            token = torch.nn.functional.one_hot(secret, 8).float()
            slots = torch.stack((talk.write(token, torch.zeros_like(facts)), torch.zeros(64, 8)), 1)
            guess = talk.read(facts, slots, torch.zeros(64, 1))
            tune.zero_grad()
            torch.nn.functional.cross_entropy(guess, secret).backward()
            tune.step()
        self.assertGreater((guess.argmax(1) == secret).float().mean().item(), 0.95)


class Walking(unittest.TestCase):
    MOVES = ((), ("forward",), ("forward", "left"), ("forward", "right"), ("forward", "sprint"))
    TURNS, SEEKS = [[0, -3, 3, -9, 9], [0, -3, 3]], (0, -15, 15, -40, 40, -90, 90)

    def test_teacher_turns_then_sprints(self):
        from trail import lesson

        do = lambda way, view=(0.0, 0.0), stuck=False: lesson(dict(pos=[0, 0, 0], way=way, clip=5), view, stuck, self.MOVES, self.TURNS, self.SEEKS)
        self.assertEqual(do([500, 0, 0]), (4, 0, 0, 3, 0, 0))  # 正前方：冲刺
        self.assertEqual(do([0, 500, 0])[5], 5)  # 在左边 90°：左转
        self.assertEqual(do([500, -123, 0])[1], 4)  # 偏右 14°：慢慢修正
        self.assertEqual(do([500, 0, 0], (30.0, 0.0))[2], 1)  # 低着头：抬起来
        self.assertEqual(do([500, -87, 0], stuck=True)[0], 3)
        self.assertIsNone(do(None))

    def test_only_moves_when_nobody_in_sight(self):
        import torch
        from trail import PLACE, Trail, place

        me, trail = dict(pos=[0, 0, 0], time=9.0), Trail(5)
        torch.nn.init.ones_(trail.net[-1].weight)
        at = [place(me, dict(me, time=0.0), dict(me, time=8.3), 0, clear, 9.0) for clear in (True, False)]
        self.assertEqual([len(a) for a in at], [PLACE, PLACE])
        self.assertEqual(at[0][11], 1.0)  # 没走动
        got = trail(torch.tensor(at)).abs().sum(1)
        self.assertGreater(got[0].item(), 0)
        self.assertEqual(got[1].item(), 0)

    def test_closes_in_only_to_gun_range(self):
        from trail import approach

        at = lambda x: dict(pos=[x, 0, 0])
        self.assertEqual(approach(at(0), at(50), [[600, 0, 0]], "手枪冲锋枪"), 50)
        self.assertEqual(approach(at(0), at(50), [[600, 0, 0]], "狙击枪"), 0)
        self.assertEqual(approach(at(50), at(0), [[600, 0, 0]], "手枪冲锋枪"), -50)
        self.assertEqual(approach(at(0), at(50), [], "手枪冲锋枪"), 0)

    def test_camps_at_every_distance(self):
        from stage_env import Arena
        from stages import Trek

        arena, trek = Arena.__new__(Arena), Trek()
        arena.rng, arena.lanes, put = random.Random(3), [0] * 6, {}
        arena.load()
        arena.put = lambda i, lane, x, y, z, yaw, gun=None: put.__setitem__(i, (x, y, z))
        for k in range(11):
            arena.want = Trek(k / 10).far()
            for _ in range(5):
                self.assertLess(abs(arena.deal_trek(["g"] * 6) / arena.want - 1), 0.16)
                self.assertEqual(len(set(put.values())), 6)
        for _ in range(8):
            trek.record(True)
        self.assertEqual(trek.level, 0.1)


class Healing(unittest.TestCase):
    def test_remedy(self):
        from medic import remedy

        self.assertIsNone(remedy(hurt()))
        self.assertEqual(remedy(hurt(shield=0)), "battery")
        self.assertEqual(remedy(hurt(health=30)), "kit")
        self.assertIsNone(remedy(hurt(health=30, shield=0, batteries=0, kits=0)))

    @patch("medic.AILING", 0)
    def test_one_battery(self):
        """按一次键、坚持到数量减少，然后把补回的护盾记作收益。"""
        from medic import Medic, Patient

        medic = Medic()
        medic.decide = lambda state: True
        p = Patient(medic)
        keys = [p.tick(hurt(health=30, shield=0), False, t / 2) for t in range(10)]
        self.assertEqual(keys, ["battery"] + [None] * 9)
        self.assertIsNone(p.tick(hurt(health=30, batteries=0), False, 5.5))
        self.assertEqual((p.used, p.kind), (1, None))
        self.assertIsNone(p.tick(hurt(health=30, batteries=0), False, 6.0))  # 收尾动作里不按下一个
        self.assertEqual(p.tick(hurt(health=30, batteries=0), False, 6.5), "kit")
        self.assertEqual(medic.memory[-1][2], 1.0)

    @patch("medic.AILING", 0)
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
        for _ in range(120):  # 60 回合时约四分之一的随机初值还没学会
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
        for _ in range(3 * 8):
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
