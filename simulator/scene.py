import json

RANGE = "mp_rr_canyonlands_staging_mu1"

# 服务端只在回合之间摆放拾取物、假人和玩家。保留玩家原有的主武器。
CLEAN = """
if ("r5cTrial" in p.s) {
    table old=expect table(p.s.r5cTrial);
    entity dummy=expect entity(old.dummy);
    entity loot=expect entity(old.loot);
    entity held=p.GetNormalWeapon(expect int(old.slot));
    if (IsValid(dummy) && IsAlive(dummy)) dummy.Destroy();
    if (IsValid(loot)) loot.Destroy();
    if (IsValid(held) && held.GetEncodedEHandle()==old.weapon
        && held.GetWeaponClassName()=="mp_weapon_lmg") {
        p.TakeWeaponByEntNow(held);
        p.SetActiveWeaponBySlot(eActiveInventorySlot.mainHand,WEAPON_INVENTORY_SLOT_PRIMARY_2);
    };
    delete p.s.r5cTrial;
};
"""

SPAWN = (
    CLEAN
    + """
int slot=WEAPON_INVENTORY_SLOT_PRIMARY_0;
if (IsValid(p.GetNormalWeapon(slot))) slot=WEAPON_INVENTORY_SLOT_PRIMARY_1;
if (IsValid(p.GetNormalWeapon(slot))) continue;
p.SetVelocity(<0,0,0>);
p.SetOrigin(<-6330,1100,-78.5>);
p.SnapEyeAngles(<12,180,0>);
p.SetActiveWeaponBySlot(eActiveInventorySlot.mainHand,WEAPON_INVENTORY_SLOT_PRIMARY_2);
vector pos=<-6510,TARGET_Y,-81>;
entity d=SpawnNPCTrainingDummy(pos,<0,0,0>,3);
if (!IsValid(d)) continue;
AddToUltimateRealm(p,d);
d.SetSkin(1);
d.SetAngles(<0,0,0>);
entity g=SpawnGenericLoot("mp_weapon_lmg",<-6388,1100,-33>,<0,90,-90>,-1);
if (!IsValid(g)) { d.Destroy(); continue; };
table m={dummy=d,loot=g,slot=slot,weapon=-1,death=-1.0,attacker=-1,source=-1};
p.s.r5cTrial <- m;
AddEntityCallback_OnKilled(d,void function(entity victim,var info) : (m) {
    entity a=DamageInfo_GetAttacker(info);
    m.attacker=IsValid(a)?a.GetEncodedEHandle():-1;
    m.source=DamageInfo_GetDamageSourceIdentifier(info);
    m.death=Time();
});
rows.append({target=d.GetEncodedEHandle(),slot=slot,loot=g.GetEncodedEHandle()});
"""
)

# 用死亡回调中的攻击者、武器伤害类型和时间判定。实体消失本身不算击杀。
READ = """
if (!("r5cTrial" in p.s)) continue;
table m=expect table(p.s.r5cTrial);
entity d=expect entity(m.dummy);
entity g=expect entity(m.loot);
entity w=p.GetNormalWeapon(expect int(m.slot));
bool picked=IsValid(w) && w.GetWeaponClassName()=="mp_weapon_lmg" && !IsValid(g);
if (picked && m.weapon==-1) m.weapon=w.GetEncodedEHandle();
bool alive=IsValid(d) && IsAlive(d);
rows.append({time=Time(),ground=p.IsOnGround(),loot=IsValid(g),
    pos=p.GetOrigin(),eye=p.EyePosition(),angles=p.EyeAngles(),
    target=alive?d.GetOrigin():<0,0,0>,
    picked=picked,weapon=m.weapon,clip=picked?w.GetWeaponPrimaryClipCount():-1,
    alive=alive,hp=alive?d.GetHealth():0,shield=alive?d.GetShieldHealth():0,
    death=m.death,attacker=m.attacker,source=m.source,
    credited=m.attacker==p.GetEncodedEHandle() && m.source==eDamageSourceId.mp_weapon_lmg});
"""


class Scene:
    def __init__(self, query, handle, shared=False):
        # shared=True 允许同局还有其他玩家；默认保持单人实验的检查。
        self.query = query
        alone = "true" if shared else "players.len()==1"
        self.start = f"""
        array rows; array<entity> players=GetPlayerArray();
        foreach(entity p in players) {{
            if (GetMapName()!="{RANGE}" || !({alone}) || p.IsBot()
                || p.GetEncodedEHandle()!={int(handle)} || !IsAlive(p)) continue;
        """
        self.read_cmd = self.command(READ)

    def command(self, body):
        end = "} AgentLink_Reply(Agent_Json({rows=rows}));"
        return " ".join((self.start + body + end).split())

    def run(self, cmd):
        rows = json.loads(self.query(cmd)["reply"])["rows"]
        if len(rows) != 1:
            raise RuntimeError("检查单人靶场、角色和可用武器槽")
        return rows[0]

    def reset(self, offset):
        return self.run(
            self.command(SPAWN.replace("TARGET_Y", str(1100 + offset)))
        )

    def sample(self):
        return self.run(self.read_cmd)

    def clear(self):
        self.run(self.command(CLEAN + "rows.append(true);"))
