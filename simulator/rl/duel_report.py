import json,sys,math
import numpy as np
sys.path.insert(0,".")
from actions import DX,DY
from duel_task import label
F=83.27; D=.0374/3; DX=np.array(DX)*D
rows=[json.loads(l) for l in open(sys.argv[1]+"/rounds.jsonl")]
out=[]; total=0; hit=[]
for n,r in enumerate(rows):
    st=r["initial"]
    for s in r["steps"]:
        for i in (0,1):
            o=st[i]; total+=1; d=math.dist(o["eye"],o["target"])
            if s["states"][1-i]["hits"]>st[1-i]["hits"]: hit.append(d)
            u,v,shown,_=label(o,F); a=s["actions"][i]
            if o["visible"] and shown:
                e=math.degrees(math.atan(u/F)); out.append((n,d,e,DX[a[1]],a[3]==1,abs(e)<math.degrees(math.atan(16/d))))
        st=s["states"]
o=np.array(out,float); print("rounds",len(rows),"samples",total,"usable labels",len(o),"hits at distance pct",np.percentile(hit,[10,50,90]).round())
for name,part in (("first half",o[o[:,0]<len(rows)/2]),("second half",o[o[:,0]>=len(rows)/2])):
    print(name)
    for lo,hi in ((0,120),(120,200),(200,300),(300,450),(450,5000)):
        b=part[(part[:,1]>=lo)&(part[:,1]<hi)]
        if len(b)<20: print(lo,hi,"n",len(b)); continue
        w=b[abs(b[:,2])>3]; t=w[w[:,3]!=0]; side=np.sign(t[:,3])==np.sign(t[:,2])
        print(f"{lo}-{hi} n {len(b)} height px {72*F/np.median(b[:,1]):.0f} | correct side {side.mean():.2f} +-{1/np.sqrt(len(t)):.2f} | fire {b[:,4].mean():.2f} | aligned {b[:,5].mean():.2f} aligned when firing {b[b[:,4]==1][:,5].mean():.2f}")
