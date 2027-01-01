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

RESET = """
p.SetVelocity(<0,0,0>);
p.SetOrigin(<X,Y,FLOOR>);
p.SnapEyeAngles(<0,YAW,0>);
Inventory_SetPlayerEquipment(p,"ARMOR_ITEM","armor");
p.SetHealth(HEALTH); p.SetShieldHealthMax(SHIELD); p.SetShieldHealth(SHIELD);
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
p.s.r5cDuel <- {foe=f.GetEncodedEHandle(),over=false,lost=-1.0,taken=0.0,hits=0};
"""

TURN = """
vector v=p.EyeAngles(); float pitch=v.x+DY; if (pitch>80) pitch=80.0; if (pitch < -80.0) pitch=-80.0;
p.SnapEyeAngles(<pitch,v.y+DX,0>);
"""

READ = """
table m=expect table(p.s.r5cDuel);
entity w=p.GetActiveWeapon(eActiveInventorySlot.mainHand);
TraceResults t=TraceLine(p.EyePosition(),f.EyePosition()-<0,0,15>,[p,f],TRACE_MASK_SHOT,TRACE_COLLISION_GROUP_NONE);
rows.append({name=p.GetPlayerName(),time=Time(),alive=IsAlive(p),pos=p.GetOrigin(),
    eye=p.EyePosition(),angles=p.EyeAngles(),hp=p.GetHealth(),shield=p.GetShieldHealth(),
    target=f.GetOrigin(),visible=t.fraction>0.99,
    clip=(IsValid(w) && w.GetWeaponClassName()=="WEAPON")?w.GetWeaponPrimaryClipCount():-1,
    zoom=p.GetZoomFrac(),taken=m.taken,hits=m.hits,lost=m.lost});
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
                HOOK
                + RESET.replace("X,Y", f"{x + self.rng.uniform(-15, 15) * jitter:.1f},"
                                f"{y + self.rng.uniform(-30, 30) * hidden * jitter:.1f}")
                .replace("RESERVE", str(RESERVE))
                .replace("FLOOR", str(FLOOR))
                .replace("YAW", f"{yaw + self.rng.choice((-1, 1)) * self.rng.uniform(*facing):.1f}")
                .replace("ARMOR_ITEM", ARMOR)
                .replace("MODS_LIST", MODS)
                .replace("HEALTH)", f"{HEALTH})")
                .replace("SHIELD)", f"{SHIELD})")
            )
        self.run(*bodies)
