"""靶场里的 3v3：六个客户端分两队，共用一个空间，没有人机。

    R5C_FRAMES=<帧目录> python linux/squads.py <agentlink.token> [回合数]

回合开始时两队在蓝色集装箱北侧相对出生，R99 + 紫甲；一队全部被打空或超时结束。
致命一击在伤害回调里归零，被打空的人移到场外等下一回合，不会真的死亡。
操作由脚本完成：它读服务端坐标瞄准，只用来验证场景和当陪练，不是训练出的策略。
"""

import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duel_scene import ARMOR, FLOOR, HEALTH, MODS, SHIELD, WEAPON  # noqa: E402
from agentlink import AgentLink  # noqa: E402
from clients import Client  # noqa: E402

TEAM = 3
LIMIT = 30.0
DEGREES = 0.0748  # 每个鼠标计数转多少度（不开镜）
WEST, EAST = (-1440.0, 0.0), (-960.0, 180.0)  # x、朝向
ROWS = (1215.0, 1290.0, 1360.0)
BENCH = (-6930.0, 100.0, -18.0)  # 被打空后去大厅等

FIND = 'table<string,entity> e; foreach(entity q in GetPlayerArray()) e[q.GetPlayerName()] <- q; array rows; '
DONE = " AgentLink_Reply(Agent_Json({rows=rows}));"

HOOK = """
if (!("r5cSquad" in p.s)) {
    p.s.r5cSquad <- {out=true,team=0,taken=0.0,dealt=0.0,downs=0};
    AddEntityCallback_OnDamaged(p,void function(entity v,var info) {
        table m=expect table(v.s.r5cSquad);
        entity a=DamageInfo_GetAttacker(info);
        bool fair=!expect bool(m.out) && IsValid(a) && a.IsPlayer() && ("r5cSquad" in a.s);
        if (fair) { table k=expect table(a.s.r5cSquad); fair=!expect bool(k.out) && expect int(k.team)!=expect int(m.team); };
        if (!fair) { DamageInfo_SetDamage(info,0.0); return; };
        table k=expect table(a.s.r5cSquad);
        float d=DamageInfo_GetDamage(info);
        float left=float(v.GetHealth()+v.GetShieldHealth());
        if (d>=left) { m.out=true; d=left; k.downs=expect int(k.downs)+1; DamageInfo_SetDamage(info,0.0); };
        m.taken=expect float(m.taken)+d; k.dealt=expect float(k.dealt)+d;
    });
};
"""

ARM = """
table m=expect table(p.s.r5cSquad);
m.out=false; m.team=SIDE; m.taken=0.0; m.dealt=0.0; m.downs=0;
p.SetVelocity(<0,0,0>); p.SetOrigin(<X,Y,FLOOR>); p.SnapEyeAngles(<0,YAW,0>);
Inventory_SetPlayerEquipment(p,"ARMOR_ITEM","armor");
p.SetHealth(HP); p.SetShieldHealthMax(SP); p.SetShieldHealth(SP);
entity w=p.GetNormalWeapon(WEAPON_INVENTORY_SLOT_PRIMARY_0);
if (!IsValid(w) || w.GetWeaponClassName()!="GUN") {
    if (IsValid(w)) p.TakeWeaponByEntNow(w);
    p.GiveWeapon("GUN",WEAPON_INVENTORY_SLOT_PRIMARY_0,MODS);
    w=p.GetNormalWeapon(WEAPON_INVENTORY_SLOT_PRIMARY_0);
};
w.SetWeaponPrimaryClipCount(w.GetWeaponPrimaryClipCountMax());
p.AmmoPool_SetCapacity(200); p.AmmoPool_SetCount(w.GetWeaponAmmoPoolType(),200);
p.SetActiveWeaponBySlot(eActiveInventorySlot.mainHand,WEAPON_INVENTORY_SLOT_PRIMARY_0);
"""


class Squads:
    def __init__(self, query, names):
        """names 前一半是甲队，后一半是乙队。"""
        self.query, self.names, self.size = query, names, len(names) // 2
        self.rng = random.Random(7)

    def run(self, body):
        code = " ".join((FIND + body + DONE).split())
        return json.loads(self.query(code)["reply"])["rows"]

    def setup(self):
        """以两名队长现有的队伍号分队，全部放进一号的空间，装上伤害回调。"""
        body = f'entity a=e["{self.names[0]}"];'
        for i, n in enumerate(self.names):
            lead = self.names[i // self.size * self.size]
            body += f'if (true) {{ entity p=e["{n}"]; '
            if i == self.size:  # 乙队队长需要一个没人用的队伍号
                body += (
                    "if (p.GetTeam()==a.GetTeam()) { for (int t=2;t<20;t++) "
                    "if (GetPlayerArrayOfTeam(t).len()==0) { SetTeam(p,t); break; }; }; "
                )
            elif i:
                body += f'if (p.GetTeam()!=e["{lead}"].GetTeam()) SetTeam(p,e["{lead}"].GetTeam()); '
            if i:
                body += (
                    "p.RemoveFromAllRealms(); p.AddToOtherEntitysRealms(a); "
                    "foreach(entity w in p.GetMainWeapons()) { w.RemoveFromAllRealms(); "
                    "w.AddToOtherEntitysRealms(a); }; "
                )
            body += HOOK + "rows.append([p.GetPlayerName(),p.GetTeam(),p.DoesShareRealms(a)]); };"
        return self.run(body)

    def sideline(self, others):
        """不上场的客户端去大厅站着，伤害无效。"""
        x, y, z = BENCH
        self.run("".join(
            f'if (true) {{ entity p=e["{n}"]; {HOOK} table m=expect table(p.s.r5cSquad); m.out=true; '
            f"p.SetOrigin(<{x + 60},{y + 60 * i},{z}>); }};" for i, n in enumerate(others)
        ))  # fmt: skip

    def face_off(self):
        """标定鼠标延迟前站到互不遮挡的位置。"""
        self.run("".join(
            f'e["{n}"].SetOrigin(<{WEST[0] + 80 * i},{ROWS[i % 2]},{FLOOR}>); e["{n}"].SnapEyeAngles(<4,0,0>);'
            for i, n in enumerate(self.names)
        ))  # fmt: skip

    def reset(self, swap, gap=480.0, turn=0.0):
        """gap：两队相距多远；turn：出生朝向最多偏离多少度。"""
        body = ""
        for i, n in enumerate(self.names):
            side = i // self.size
            x, yaw = (WEST, EAST)[side ^ swap]
            x = (WEST[0] + EAST[0]) / 2 + (x - (WEST[0] + EAST[0]) / 2) * gap / (EAST[0] - WEST[0])
            x += self.rng.uniform(-20, 20)
            y = ROWS[i % self.size] + self.rng.uniform(-15, 15)
            yaw += self.rng.uniform(-turn, turn)
            code = ARM
            for a, b in (
                ("X,Y,FLOOR", f"{x:.1f},{y:.1f},{FLOOR}"), ("YAW", f"{yaw:.1f}"), ("SIDE", str(side)),
                ("ARMOR_ITEM", ARMOR), ("(HP)", f"({HEALTH})"), ("(SP)", f"({SHIELD})"),
                ('"GUN"', f'"{WEAPON}"'), ("MODS", MODS),
            ):  # fmt: skip
                code = code.replace(a, b)
            body += f'if (true) {{ entity p=e["{n}"]; {code} }};'
        self.run(body)

    def read(self):
        """每人一行；see、near 是此刻看得见的对手、队友的下标。"""
        names = json.dumps(self.names, ensure_ascii=False)
        return self.run(
            f"array<string> ns={names}; for (int i=0;i<ns.len();i++) {{ entity p=e[ns[i]]; "
            "table m=expect table(p.s.r5cSquad); array see; array near; "
            "for (int j=0;j<ns.len();j++) { entity f=e[ns[j]]; table o=expect table(f.s.r5cSquad); "
            "if (i==j || expect bool(o.out) || expect bool(m.out)) continue; "
            "TraceResults t=TraceLine(p.EyePosition(),f.EyePosition()-<0,0,15>,[p,f],"
            "TRACE_MASK_SHOT,TRACE_COLLISION_GROUP_NONE); if (t.fraction>0.99) { "
            "if (expect int(o.team)==expect int(m.team)) near.append(j); else see.append(j); }; }; "
            "entity w=p.GetActiveWeapon(eActiveInventorySlot.mainHand); "
            "rows.append({time=Time(),pos=p.GetOrigin(),eye=p.EyePosition(),angles=p.EyeAngles(),"
            "left=p.GetHealth()+p.GetShieldHealth(),out=m.out,team=m.team,dealt=m.dealt,taken=m.taken,downs=m.downs,"
            "see=see,near=near,clip=IsValid(w)?w.GetWeaponPrimaryClipCount():-1}); };"
        )

    def bench(self, who):
        x, y, z = BENCH
        self.run("".join(
            f'e["{self.names[i]}"].SetOrigin(<{x},{y + 60 * i},{z}>);' for i in who
        ))  # fmt: skip


def aim(me, foe):
    """准星到对手胸口还差多少度（右正、下正）以及距离。"""
    d = [foe["pos"][k] - me["eye"][k] for k in range(3)]
    d[2] += 45
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    return (me["angles"][1] - yaw + 180) % 360 - 180, pitch - me["angles"][0], math.dist(me["eye"], foe["pos"])


class Script:
    """一个角色的脚本操作：打最近的可见对手，没人可见就朝最近的对手走。"""

    def __init__(self, client, rng):
        self.client, self.rng = client, rng
        self.strafe, self.until = "A", 0.0

    def act(self, me, rows):
        foes = [r for r in rows if r["team"] != me["team"] and not r["out"]]
        if me["out"] or not foes:
            self.client.act()
            return
        seen = [rows[j] for j in me["see"]]
        right, down, far = min((aim(me, f) for f in seen or foes), key=lambda a: a[2])
        if time.time() > self.until:
            self.strafe = self.rng.choice("AD")
            self.until = time.time() + self.rng.uniform(0.4, 1.0)
        keys = [self.strafe]
        if not seen or far > 300:
            keys.append("W")
        if me["clip"] == 0:
            keys.append("R")
        elif seen and abs(right) < 4 and abs(down) < 4:
            keys.append("MOUSE1")
        # 服务端读数约晚 50 ms，只修正一部分，避免来回过冲。
        step = [max(-25.0, min(25.0, 0.4 * v)) / DEGREES for v in (right, down)]
        self.client.act(keys, dx=round(step[0]), dy=round(step[1]))


def main():
    query = AgentLink(os.path.join(os.environ["R5C_FRAMES"], "server.sock"), sys.argv[1])
    found = json.loads(query(
        "array rows; foreach(entity p in GetPlayerArray()) if (!p.IsBot()) rows.append(p.GetPlayerName());"
        " AgentLink_Reply(Agent_Json({rows=rows}));"
    )["reply"])["rows"]  # fmt: skip
    extra = sorted((n for n in found if n.startswith("Player") and n[6:].isdigit()), key=lambda n: int(n[6:]))
    names = [n for n in found if n not in extra] + extra
    if len(names) != 2 * TEAM:
        raise SystemExit(f"需要 {2 * TEAM} 人，现在是 {len(names)} 人")
    squads, rng = Squads(query, names), random.Random(3)
    print(squads.setup(), flush=True)
    slots = [1, *(int(n[6:]) for n in extra)]  # 附加客户端的玩家名是 Player<编号>
    hands = [Script(Client(os.environ["R5C_FRAMES"], n), rng) for n in slots]
    wins = [0, 0, 0]
    for n in range(int(sys.argv[2]) if len(sys.argv) > 2 else 10**9):
        for h in hands:
            h.client.act()
        squads.reset(n % 2)
        time.sleep(0.5)
        start, benched = time.time(), set()
        while True:
            rows = squads.read()
            left = [sum(not r["out"] for r in rows if r["team"] == s) for s in (0, 1)]
            if not all(left) or time.time() - start > LIMIT:
                break
            for h, r in zip(hands, rows):
                h.act(r, rows)
            if new := {i for i, r in enumerate(rows) if r["out"]} - benched:
                squads.bench(new)
                benched |= new
        result = 2 if left[0] == left[1] else int(left[1] > left[0])
        wins[result] += 1
        print(json.dumps(dict(
            round=n + 1, seconds=round(time.time() - start, 1), left=left, wins=wins,
            dealt=[round(r["dealt"]) for r in rows], downs=[r["downs"] for r in rows],
        )), flush=True)  # fmt: skip
        for h in hands:
            h.client.act()
        time.sleep(1.5)


if __name__ == "__main__":
    main()
