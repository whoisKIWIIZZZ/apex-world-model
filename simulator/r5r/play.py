"""脚本陪练跑竞技场：play.py [秒] [枪]。瞄准由服务端函数 RL_Bot 给，移动 / 开火 / 换弹走真实键鼠。打印回合、买枪、伤害。"""
import sys,time,random,os,itertools; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE,os.environ.get("R5C_LINUX",HERE+"/../linux")]  # clients.py 所在目录
from rcon import connect; from clients import Client
T=float(sys.argv[1]) if len(sys.argv)>1 else 50; gun=sys.argv[2] if len(sys.argv)>2 else "mp_weapon_r97"
d="/dev/shm/r5r-g1/"; c={f"Player{n}":Client("/dev/shm/r5r-g1",n) for n in range(1,7) if os.path.exists(d+("R5C-S31" if n==1 else f"client-{n}")+".shm")}
r=connect(); K="team alive hp shield x y z pitch yaw money gun clip damage seen".split()
ids=itertools.count(1)
def state():
    i=next(ids); r.script(f"RL_State({i})"); end=time.time()+1
    while time.time()<end:
        for l in r.lines(.25):
            if l.startswith(f"RL{i}|"):
                f=l.split("|"); P={}
                for q in f[6:]:
                    v=q.split(","); P[v[0]]={k:(x if k=="gun" else int(x)) for k,x in zip(K,v[1:])}
                return dict(t=float(f[1]),phase=int(f[2]),round=int(f[3]),buy=f[4]=="1",wins=f[5],P=P)
            if "ERROR" in l: print("!",l[:200])
    return None
class Hand:
    def __init__(self,c): self.c=c
    def act(self,keys=()):
        a=self.c.act(list(keys))
        if "未知按键" in str(a.get("error")): raise SystemExit(a)
c={k:Hand(v) for k,v in c.items()}
end=time.time()+T; key=None; last={}; n=0; bought=None; old={}
side={k:(random.choice("AD"),0.) for k in c}
try:
    while time.time()<end:
        s=state()
        if not s: print("没有状态"); time.sleep(1); continue
        n+=1; P=s["P"]; k=(s["phase"],s["round"],s["buy"],s["wins"])
        if k!=key: print(f"{s['t']:.1f} 阶段{k[0]} 第{k[1]}回合 买枪={k[2]} 比分{k[3]} |"," ".join(f"{a}:{'AB'[q['team']%2]}{q['hp']}+{q['shield']} ${q['money']} {q['gun'][10:]}" for a,q in P.items()),flush=True); key=k
        for a,q in P.items():
            if old.get(a,{}).get("alive") and not q["alive"]: print(f"  {s['t']:.1f} {a} 倒下",flush=True)
        old=P
        if s["buy"] and bought!=s["round"]: r.script(f'RL_Buy("{gun}")'); bought=s["round"]
        fight=any(q["alive"] for q in P.values()) and not s["buy"] and len({q["team"] for q in P.values() if q["alive"]})>1 and s["round"]>0 and s["phase"]==4
        if fight: r.script("RL_Bot()")
        for a,k2 in c.items():
            q=P.get(a)
            if not q or not fight or not q["alive"]: k2.act(); continue
            w,t=side[a]
            if time.time()>t: w=random.choice("AD"); side[a]=(w,time.time()+random.uniform(.4,1.1))
            o=last.get(a); stuck=o and abs(o[0]-q["x"])+abs(o[1]-q["y"])<12; last[a]=(q["x"],q["y"])
            if q["clip"]==0: k2.act([w,"R"])
            elif q["seen"]: k2.act([w]+(["MOUSE1"] if n%8 else []))
            else: k2.act(["W","LSHIFT"]+([w,"E" if n%12<2 else "SPACE"] if stuck else []))
finally:
    for k2 in c.values(): k2.act()
print(f"{n/T:.1f} 次/秒"); print({a:f"伤害{q['damage']} 血{q['hp']}" for a,q in P.items()})
