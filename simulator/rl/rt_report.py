"""按回合段汇总 60 Hz 训练：python rt_report.py <run 目录> [段数]"""
import json,sys
R=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 8
m=[json.loads(l)["metrics"] for l in open(R+"/rounds.jsonl")]; k=max(1,-(-len(m)//n))
for i in range(0,len(m),k):
    b=m[i:i+k]; a=lambda f:sum(map(f,b))/len(b)
    f=[t for x in b for t in x.get("faced",[])]
    if f: print("      drill %.2f turn %.0f faced<1s %.2f never %.2f median %.2f s spin %.0f deg/s"%(a(lambda x:x["drill"]),a(lambda x:x["turn"]),sum(t is not None and t<=1 for t in f)/len(f),f.count(None)/len(f),sorted(99 if t is None else t for t in f)[len(f)//2],a(lambda x:sum(x.get("spin",[0]))/2)))
    print("%4d+ hidden %.2f decided %.2f met %.2f hits %.1f dmg %.0f best_dmg %.0f tail(<25/25-99/100-199/200) %s visible %.2f inview %.2f ads %.2f ads_firing %.2f sec %.1f hz %.1f"%(b[0]["round"],a(lambda x:x.get("hidden",1)),a(lambda x:x["winner"] is not None),a(lambda x:sum(x["damage"])>0),a(lambda x:sum(x["hits"])),a(lambda x:sum(x["damage"])),a(lambda x:max(x["damage"])),"/".join(str(sum(lo<=max(x["damage"])<hi for x in b)) for lo,hi in ((0,25),(25,100),(100,200),(200,999))),a(lambda x:x["visible"]),a(lambda x:x["inview"]),a(lambda x:x.get("ads",0)),a(lambda x:x.get("ads_firing",0)),a(lambda x:x["elapsed"]),a(lambda x:x["hz"])))
for name in ("north","west","east",None):   # 各场地；None 为蓝箱
    b=[x for x in m if "site" in x and x["site"]==name]
    if b: f=[t for x in b for t in x["faced"]]; print("site %-6s n%d faced<1s %.2f decided %.2f best_dmg %.0f"%(name or "box",len(b),sum(t is not None and t<=1 for t in f)/len(f),sum(x["winner"] is not None for x in b)/len(b),sum(max(x["damage"]) for x in b)/len(b)))
u=[json.loads(l) for l in open(R+"/updates.jsonl")]
print("aim_error",[x["aim_error_deg"] for x in u][-16:]); print("hear_side",[x.get("hear_side") for x in u][-16:]); print("level",[x.get("level") for x in u][::max(1,len(u)//16)]); print("kl",[x["kl"] for x in u][-8:])
try:
 e=[json.loads(l) for l in open(R+"/evals.jsonl")]; s=[x["score"] for x in e]; print("eval damage ours/theirs",[(x["damage"][x["side"]],x["damage"][1-x["side"]]) for x in e][-12:]); print("eval vs start: win",s.count(1),"loss",s.count(0),"draw",s.count(None))
except FileNotFoundError: pass
