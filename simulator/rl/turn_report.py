import json,sys,math
import numpy as np
sys.path.insert(0,".")
DX=np.array((0,-56,56,-210,210,-640,640,-1280,1280))*0.0374/9
def brg(s):
    x,y=s["target"][0]-s["eye"][0],s["target"][1]-s["eye"][1]
    return (s["angles"][1]-math.degrees(math.atan2(y,x))+180)%360-180   # 正 = 对手在右
for R in sys.argv[1:]:
    rate=[];side=[];lost=[];big=[];los=[];net=[];tot=[];ang=[];per=[]
    for l in open(R+"/rounds.jsonl"):
        r=json.loads(l); h=r["history"]
        for i in (0,1):
            st=[x[1][i] for x in h]; t=np.array([x[0] for x in h]); b=np.array([brg(s) for s in st]); yaw=np.unwrap([math.radians(s["angles"][1]) for s in st])*57.2958
            out=np.abs(b)>60; ang+=list(np.abs(b)); los+=[s["visible"] for s,o in zip(st,out) if o]
            k=0
            while k<len(b)-10:
                if out[k] and (k==0 or not out[k-1]):
                    e=k
                    while e<len(b) and out[e]: e+=1
                    lost.append((t[min(e,len(b)-1)]-t[k], e<len(b)))
                    k=e
                else: k+=1
            for k in range(0,len(b)-20,20):   # 每 1 秒一段
                if out[k:k+20].all():
                    d=-(yaw[k+20]-yaw[k]); net.append(abs(d)); tot.append(np.abs(np.diff(yaw[k:k+21])).sum()); side.append(np.sign(d)==np.sign(b[k]) if abs(d)>5 else np.nan)
        for a in r["actions"]: per.append(np.mean(np.abs(DX[np.array(a)[:,1]])))
    L=np.array(lost,float); s=np.array(side,float)
    print(R.split("/")[-1]); print("  |bearing|>60 deg: %.0f%% of time (random facing would be 67%%); of that, line of sight clear %.0f%%"%(100*np.mean(np.array(ang)>60),100*np.mean(los)))
    print("  1 s windows out of view n%d: net turn median %.0f deg, path %.0f deg, toward opponent %.2f of %d that turned >5"%(len(net),np.median(net),np.median(tot),np.nanmean(s),np.isfinite(s).sum()))
    print("  loss episodes n%d: re-acquired %.2f, median duration %.1f s, p90 %.1f s"%(len(L),L[:,1].mean(),np.median(L[:,0]),np.percentile(L[:,0],90)))
