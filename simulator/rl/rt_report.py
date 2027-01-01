"""按回合段汇总 60 Hz 训练：python rt_report.py <run 目录> [段数]"""
import json,sys
R=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 8
m=[json.loads(l)["metrics"] for l in open(R+"/rounds.jsonl")]; k=max(1,-(-len(m)//n))
for i in range(0,len(m),k):
    b=m[i:i+k]; a=lambda f:sum(map(f,b))/len(b)
    print("%4d+ hidden %.2f decided %.2f met %.2f hits %.1f dmg %.0f visible %.2f inview %.2f ads %.2f ads_firing %.2f sec %.1f hz %.1f"%(b[0]["round"],a(lambda x:x.get("hidden",1)),a(lambda x:x["winner"] is not None),a(lambda x:sum(x["damage"])>0),a(lambda x:sum(x["hits"])),a(lambda x:sum(x["damage"])),a(lambda x:x["visible"]),a(lambda x:x["inview"]),a(lambda x:x.get("ads",0)),a(lambda x:x.get("ads_firing",0)),a(lambda x:x["elapsed"]),a(lambda x:x["hz"])))
u=[json.loads(l) for l in open(R+"/updates.jsonl")]
print("aim_error",[x["aim_error_deg"] for x in u][-16:]); print("hear_side",[x.get("hear_side") for x in u][-16:]); print("level",[x.get("level") for x in u][::max(1,len(u)//16)]); print("kl",[x["kl"] for x in u][-8:])
try: s=[json.loads(l)["score"] for l in open(R+"/evals.jsonl")]; print("eval vs start: win",s.count(1),"loss",s.count(0),"draw",s.count(None))
except FileNotFoundError: pass
