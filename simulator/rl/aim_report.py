import json,sys,math
import numpy as np
def load(R,last=None):
    out=[]; gaps=[]; rl=[]
    L=open(R+"/rounds.jsonl").readlines()
    for l in L[-last:] if last else L:
        h=json.loads(l)["history"]
        for (t0,a),(t1,b) in zip(h,h[1:]):
            for i in (0,1):
                s=b[i]; fired=a[i]["clip"]-b[i]["clip"]; hit=b[1-i]["hits"]-a[1-i]["hits"]
                rl.append(s["clip"]==0 or fired<0)
                if fired<=0 or not s["visible"]: continue
                x,y,z=[p-q for p,q in zip(s["target"],s["eye"])]; d=math.hypot(x,y)
                yaw=(math.degrees(math.atan2(y,x))-s["angles"][1]+180)%360-180
                # 正 = 目标在准星左侧；俯仰：相对躯干中心（+40），正 = 准星偏高
                pit=-math.degrees(math.atan2(z+40,d))-s["angles"][0]
                out.append((s.get("zoom",0),yaw,pit,d,fired,hit))
    return np.array(out,float),np.mean(rl)
for R,n in ((sys.argv[1],None),(sys.argv[2],120)):
    o,rl=load(R,n); print(R,"shots",int(o[:,4].sum()),"hit rate %.2f"%(o[:,5].sum()/o[:,4].sum()),"ammo0/reload frac %.2f"%rl)
    for name,m in (("hip",o[:,0]<.1),("mid",(o[:,0]>=.1)&(o[:,0]<.95)),("ads",o[:,0]>=.95)):
        b=o[m&(abs(o[:,1])<20)]
        if len(b)<50: print(" ",name,len(b)); continue
        for lo,hi in ((0,220),(220,600)):
            c=b[(b[:,3]>=lo)&(b[:,3]<hi)]
            if len(c)<50: continue
            print("  %s d%d-%d n%d hit/shot %.2f | yaw bias %+.2f spread %.2f | pitch bias %+.2f spread %.2f | half-width %.1f deg"%(name,lo,hi,len(c),c[:,5].sum()/c[:,4].sum(),np.median(c[:,1]),np.percentile(abs(c[:,1]-np.median(c[:,1])),68),np.median(c[:,2]),np.percentile(abs(c[:,2]-np.median(c[:,2])),68),math.degrees(math.atan(14/np.median(c[:,3])))))
