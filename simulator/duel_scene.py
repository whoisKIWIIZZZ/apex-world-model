"""双人对战的服务端部分：出生点、武器、友军伤害、胜负判定、视角控制。"""

import json
import math
import random

# 蓝色集装箱 x∈[-1270,-1040] y∈[1065,1160]，高 100；南侧是石堆，只能从北侧绕。
SIDES = ((-960.0, 1110.0, 180.0), (-1350.0, 1110.0, 0.0))
FLOOR = -81.0
# 近距离出生：箱子北侧平地（x −1450…−950，y 1210…1380），双方直接可见。
# 转身练习的场地：(x 范围, y 范围)，都是走得到的平地；朝向和背景各不相同。
SITES = dict(
    north=((-1440.0, -960.0), (1215.0, 1360.0)),
    west=((-1410.0, -1360.0), (1000.0, 1330.0)),
    east=((-985.0, -935.0), (970.0, 1300.0)),
)
# 捡枪任务：大厅武器架前的平地，中间有三个木箱。
HALL, HALL_FLOOR = ((-7050.0, -6810.0), (40.0, 990.0)), -19.0
CRATES = ((-6885.0, 362.0), (-6950.0, 500.0), (-6890.0, 662.0))
AMMO, ROUNDS = "bullet", 90
OPEN_CENTER, OPEN_GAP = (-1200.0, 1285.0), (240.0, 340.0)
# R99、一倍镜、紫色弹夹（27 发）；紫甲 100 护盾。
WEAPON = "mp_weapon_r97"
MODS = '["optic_cq_hcog_classic","bullets_mag_l3"]'
ARMOR = "armor_pickup_lv3"
HEALTH, SHIELD = 100, 100
RESERVE = 200
# 红色透墙轮廓；黄色的 enemy_sonar 与靶场假人同色，不用。
HIGHLIGHT = "survival_enemy_skydiving"

# 致命一击不让角色真的死亡：记录失败并清零该次伤害，省去重生等待。
# 对手以外的伤害来源（围观玩家、跌落）一律无效。
HOOK = """
if (!("r5cHook" in p.s)) {
    p.s.r5cHook <- true;
    AddEntityCallback_OnDamaged(p,void function(entity v,var info) {
        if (!("r5cDuel" in v.s)) return;
        table m=expect table(v.s.r5cDuel);
        entity a=DamageInfo_GetAttacker(info);
        if (m.over || !IsValid(a) || a.GetEncodedEHandle()!=m.foe) {
            DamageInfo_SetDamage(info,0.0); return;
        };
        float d=DamageInfo_GetDamage(info);
        float left=float(v.GetHealth()+v.GetShieldHealth());
        if (d>=left) { m.over=true; m.lost=Time(); d=left; DamageInfo_SetDamage(info,0.0); };
        m.taken=expect float(m.taken)+d; m.hits=expect int(m.hits)+1;
    });
};
"""

# 清掉上一回合放在地上的枪和子弹。
CLEAN = """
if ("r5cDuel" in p.s) {
    table old=expect table(p.s.r5cDuel);
    if ("gun" in old) {
        entity g=expect entity(old.gun); entity a=expect entity(old.ammo);
        if (IsValid(g)) g.Destroy();
        if (IsValid(a)) a.Destroy();
    };
};
"""

RESET = """
p.SetVelocity(<0,0,0>);
p.SetOrigin(<X,Y,FLOOR>);
p.SnapEyeAngles(<0,YAW,0>);
Inventory_SetPlayerEquipment(p,"ARMOR_ITEM","armor");
p.SetHealth(HEALTH); p.SetShieldHealthMax(SHIELD); p.SetShieldHealth(SHIELD);
"""

ARM = """
entity w=p.GetNormalWeapon(WEAPON_INVENTORY_SLOT_PRIMARY_0);
if (!IsValid(w) || w.GetWeaponClassName()!="WEAPON") {
    if (IsValid(w)) p.TakeWeaponByEntNow(w);
    p.GiveWeapon("WEAPON",WEAPON_INVENTORY_SLOT_PRIMARY_0,MODS_LIST);
    w=p.GetNormalWeapon(WEAPON_INVENTORY_SLOT_PRIMARY_0);
};
w.SetWeaponPrimaryClipCount(w.GetWeaponPrimaryClipCountMax());
int pool=w.GetWeaponAmmoPoolType();
p.AmmoPool_SetCapacity(RESERVE); p.AmmoPool_SetCount(pool,RESERVE);
p.SetActiveWeaponBySlot(eActiveInventorySlot.mainHand,WEAPON_INVENTORY_SLOT_PRIMARY_0);
p.s.r5cDuel <- {foe=f.GetEncodedEHandle(),over=false,lost=-1.0,taken=0.0,hits=0,loot=false,got=true};
"""

# 空手、没有子弹、背包清空；枪和子弹放在地上。
# 背包只有 10 格，路过武器架时顺手捡的东西会把它占满，之后子弹就捡不起来了。
LOOT = """
array<string> refs; array<int> counts;
foreach(item in SURVIVAL_GetPlayerInventory(p)) {
    LootData d=SURVIVAL_Loot_GetLootDataByIndex(item.type);
    refs.append(d.ref); counts.append(item.count);
};
for (int i=0;i<refs.len();i++) SURVIVAL_RemoveFromPlayerInventory(p,refs[i],counts[i]);
foreach(int slot in [WEAPON_INVENTORY_SLOT_PRIMARY_0,WEAPON_INVENTORY_SLOT_PRIMARY_1]) {
    entity w=p.GetNormalWeapon(slot);
    if (IsValid(w)) p.TakeWeaponByEntNow(w);
};
p.AmmoPool_SetCount(eAmmoPoolType.AMMO,0);
p.SetActiveWeaponBySlot(eActiveInventorySlot.mainHand,WEAPON_INVENTORY_SLOT_PRIMARY_2);
entity g=SpawnGenericLoot("WEAPON",<GUN_XY,GROUND>,<0,SPIN,90>,0);
entity a=SpawnGenericLoot("AMMO",<AMMO_XY,GROUND>,<0,0,0>,ROUNDS);
p.s.r5cDuel <- {foe=f.GetEncodedEHandle(),over=false,lost=-1.0,taken=0.0,hits=0,loot=true,got=false,gun=g,ammo=a};
"""

TURN = """
vector v=p.EyeAngles(); float pitch=v.x+DY; if (pitch>80) pitch=80.0; if (pitch < -80.0) pitch=-80.0;
p.SnapEyeAngles(<pitch,v.y+DX,0>);
"""

# stage：0 没有枪，1 有枪没子弹，2 可以打。item 是此刻该去捡的东西（自己的没了就找对手的）。
# 捡到枪时换成带镜和弹夹的同款，并清空弹匣，所以必须再捡子弹、换弹。
READ = """
table m=expect table(p.s.r5cDuel);
entity h=p.GetNormalWeapon(WEAPON_INVENTORY_SLOT_PRIMARY_0);
bool own=IsValid(h) && h.GetWeaponClassName()=="WEAPON";
if (own && !expect bool(m.got)) {
    m.got=true; p.TakeWeaponByEntNow(h);
    p.GiveWeapon("WEAPON",WEAPON_INVENTORY_SLOT_PRIMARY_0,MODS_LIST);
    h=p.GetNormalWeapon(WEAPON_INVENTORY_SLOT_PRIMARY_0);
    h.SetWeaponPrimaryClipCount(0);
    p.SetActiveWeaponBySlot(eActiveInventorySlot.mainHand,WEAPON_INVENTORY_SLOT_PRIMARY_0);
};
int stage=own?((h.GetWeaponPrimaryClipCount()+p.AmmoPool_GetCount(eAmmoPoolType.AMMO)>0)?2:1):0;
vector item=<0,0,0>; bool there=false; bool clear=false;
if (stage<2 && expect bool(m.loot)) {
    float best=99999.0;
    foreach(entity q in [p,f]) {
        table t=expect table(q.s.r5cDuel);
        if (!("gun" in t)) continue;
        entity g=expect entity(stage==0?t.gun:t.ammo);
        if (!IsValid(g)) continue;
        float far=Distance(g.GetOrigin(),p.GetOrigin());
        if (far<best) { best=far; item=g.GetOrigin(); there=true; };
    };
    if (there) {
        TraceResults r=TraceLine(p.EyePosition(),item+<0,0,8>,[p,f],TRACE_MASK_SHOT,TRACE_COLLISION_GROUP_NONE);
        clear=Distance(r.endPos,item+<0,0,8>)<25;
    };
};
entity w=p.GetActiveWeapon(eActiveInventorySlot.mainHand);
TraceResults t=TraceLine(p.EyePosition(),f.EyePosition()-<0,0,15>,[p,f],TRACE_MASK_SHOT,TRACE_COLLISION_GROUP_NONE);
rows.append({name=p.GetPlayerName(),time=Time(),alive=IsAlive(p),pos=p.GetOrigin(),
    eye=p.EyePosition(),angles=p.EyeAngles(),hp=p.GetHealth(),shield=p.GetShieldHealth(),
    target=f.GetOrigin(),visible=t.fraction>0.99,
    clip=(IsValid(w) && w.GetWeaponClassName()=="WEAPON")?w.GetWeaponPrimaryClipCount():-1,
    stage=stage,item=item,there=there,clear=clear,zoom=p.GetZoomFrac(),taken=m.taken,hits=m.hits,lost=m.lost});
"""


def players(query):
    code = (
        "array rows; foreach(entity p in GetPlayerArray()) "
        "rows.append(p.GetPlayerName()); "
        "AgentLink_Reply(Agent_Json({rows=rows}));"
    )
    return json.loads(query(code)["reply"])["rows"]


class DuelScene:
    def __init__(self, query, names):
        self.query = query
        self.names = tuple(names)
        self.rng = random.Random(42)

    def run(self, *bodies):
        """对两名玩家各执行一段脚本，一次查询完成；p 是自己，f 是对手。"""
        find = " ".join(
            f'if (q.GetPlayerName()=="{n}") e{i}=q;'
            for i, n in enumerate(self.names)
        )
        parts = "".join(
            f"if (true) {{ entity p=e{i}; entity f=e{1 - i}; {body} }};"
            for i, body in enumerate(bodies)
        )
        code = (
            "array rows; entity e0=null; entity e1=null; "
            f"foreach(entity q in GetPlayerArray()) {{ {find} }}; "
            f"{parts} AgentLink_Reply(Agent_Json({{rows=rows}}));"
        ).replace("WEAPON\"", WEAPON + '"')
        code = code.replace("MODS_LIST", MODS).replace('"AMMO"', f'"{AMMO}"').replace("Type.AMMO", f"Type.{AMMO}")
        return json.loads(self.query(" ".join(code.split()))["reply"])["rows"]

    def turn(self, turns):
        """按策略给出的相对角度转动双方视角（度，正为左转 / 低头）。"""
        bodies = [
            TURN.replace("DX", f"{dx:.3f}").replace("DY", f"{dy:.3f}")
            if dx or dy
            else ""
            for dx, dy in turns
        ]
        if any(bodies):
            self.run(*bodies)

    def read(self):
        rows = self.run(READ, READ)
        if len(rows) != 2:
            raise RuntimeError("对战玩家不完整")
        return rows

    def highlight(self, on):
        """开局短暂高亮双方轮廓，隔着集装箱也能看到对手方位。

        友军伤害打开后客户端把队友当作敌人显示，所以要用敌方高亮。
        实测约 0.35 秒完全显示，清除后约 0.17 秒消失。
        """
        body = (
            f'Highlight_SetEnemyHighlight(p,"{HIGHLIGHT}");'
            if on
            else "Highlight_ClearEnemyHighlight(p);"
        )
        self.run(body, body)

    def toggle_friendly_fire(self, leader):
        """切换靶场设置“友军伤害”。服务端只接受队长的请求。

        带参数的 UCB_SV_FRSetting_FriendlyFire 实测会关闭它，不要使用。
        当前状态读不到，调用方应以实际伤害为准。
        """
        self.query(
            "foreach(entity q in GetPlayerArray()) { "
            f'if (q.GetPlayerName()=="{leader}") '
            "UCB_SV_FRSetting_FriendlyFire_Toggle(q); }; "
            "AgentLink_Reply(Agent_Json({ok=true}));"
        )

    def face_off(self):
        """让双方在集装箱北侧空地近距离对视，用于检查伤害。"""
        self.run(
            *(
                f"p.SetOrigin(<{x},1260,{FLOOR}>); p.SnapEyeAngles(<4,{yaw},0>);"
                for x, yaw in ((-1000, 180), (-1200, 0))
            )
        )

    def spawns(self, hidden):
        """两个出生点 (x, y, 朝向)。hidden 从 0（空地相对）连续变到 1（箱子两端）。

        约 0.63 以上被箱子挡住视线，越大需要绕得越远。
        """
        x, y = OPEN_CENTER
        half = self.rng.uniform(*OPEN_GAP) / 2
        x += self.rng.uniform(-50, 50)
        aside = min(1.0, 2 * hidden)  # 先向两侧让开箱体，再向箱子后面移
        return tuple(
            (a + aside * (bx - a), y + hidden * (by - y), yaw)
            for a, (bx, by, yaw) in zip((x + half, x - half), SIDES)
        )

    def scatter(self, site):
        """在练习场地里随机取两个相距 170 以上的点，默认互相面对。"""
        while True:
            a, b = (tuple(self.rng.uniform(*r) for r in SITES[site]) for _ in range(2))
            if math.dist(a, b) >= 170:
                break
        yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        return ((*a, yaw), (*b, yaw + 180))

    def stash(self, level):
        """捡枪任务的摆放：每人 (x, y, 朝向, 枪, 子弹)。level 0–1，越大越远、越不在眼前。"""
        pick = self.rng.uniform

        def spot(near=None, low=0.0, high=0.0, margin=50):
            while True:
                if near is None:
                    x, y = (pick(*r) for r in HALL)
                else:
                    far, way = pick(low, high), pick(0, 2 * math.pi)
                    x, y = near[0] + far * math.cos(way), near[1] + far * math.sin(way)
                inside = all(a <= v <= b for v, (a, b) in zip((x, y), HALL))
                if inside and all(math.dist((x, y), c) > margin for c in CRATES):
                    return x, y

        while True:
            a, b = spot(), spot()
            if math.dist(a, b) < 380:
                continue
            out = []
            for me, foe in ((a, b), (b, a)):
                gun = spot(me, 90, 130 + 170 * level)
                ammo = spot(gun, 45, 70 + 130 * level)
                if any(math.dist(me, i) + 60 > math.dist(foe, i) for i in (gun, ammo)):
                    break
                yaw = math.degrees(math.atan2(gun[1] - me[1], gun[0] - me[0]))
                yaw += self.rng.choice((-1, 1)) * pick(0, 25 + 125 * level)
                out.append((*me, yaw, gun, ammo))
            if len(out) == 2:
                return out

    def reset_loot(self, swap, level):
        """空手出生，枪和子弹在大厅地上。"""
        stash, bodies = self.stash(level), []
        for i in range(2):
            x, y, yaw, gun, ammo = stash[i ^ swap]
            code = CLEAN + HOOK + RESET + LOOT
            for name, value in (
                ("X,Y,FLOOR", f"{x:.1f},{y:.1f},{HALL_FLOOR + 1}"), ("YAW", f"{yaw:.1f}"),
                ("AMMO_XY", "%.1f,%.1f" % ammo), ("GUN_XY", "%.1f,%.1f" % gun),
                ("GROUND", str(HALL_FLOOR + 6)), ("SPIN", f"{self.rng.uniform(0, 360):.0f}"),
                ("ROUNDS", str(ROUNDS)), ("ARMOR_ITEM", ARMOR),
                ("HEALTH)", f"{HEALTH})"), ("SHIELD)", f"{SHIELD})"),
            ):  # fmt: skip
                code = code.replace(name, value)
            bodies.append(code)
        self.run(*bodies)

    def reset(self, swap, hidden=1.0, facing=(0.0, 25.0), site=None):
        """facing：出生朝向偏离对手的角度范围（度），左右随机。

        site 给出时在该练习场地随机出生，不看 hidden。
        """
        bodies = []
        sides = self.scatter(site) if site else self.spawns(hidden)
        jitter = 0 if site else 1
        for i in range(2):
            x, y, yaw = sides[i ^ swap]
            bodies.append(
                CLEAN + HOOK
                + (RESET + ARM).replace("X,Y", f"{x + self.rng.uniform(-15, 15) * jitter:.1f},"
                                f"{y + self.rng.uniform(-30, 30) * hidden * jitter:.1f}")
                .replace("RESERVE", str(RESERVE))
                .replace("FLOOR", str(FLOOR))
                .replace("YAW", f"{yaw + self.rng.choice((-1, 1)) * self.rng.uniform(*facing):.1f}")
                .replace("ARMOR_ITEM", ARMOR)
                .replace("HEALTH)", f"{HEALTH})")
                .replace("SHIELD)", f"{SHIELD})")
            )
        self.run(*bodies)
