import json,sys,math
import numpy as np
from duel_task import bearing
S=np.array((0,-15,15,-40,40,-90,90))
L=open(sys.argv[1]+"/rounds.jsonl").readlines(); n=max(1,len(L)//4)
for g in range(0,len(L),n):
    c={k:[] for k in ("in","out")}; path=[]; flip=[]; aft=[]
    for l in L[g:g+n]:
        r=json.loads(l); h=r["history"]; T=np.array([x[0] for x in h]); 
        for i in (0,1):
            a=np.array(r["actions"][i]); m=len(a); b=np.array([bearing(x[1][i]) for x in h]); v=np.array([x[1][i]["visible"] for x in h])
            d=a[::14,5]; t=T[0]+np.arange(0,m,14)/60; k=np.clip(np.searchsorted(T,t)-1,0,len(T)-1)
            see=v[k]&(abs(b[k])<45)
            c["in"]+=list(S[d[see]]); c["out"]+=list(S[d[~see]])
            path.append(np.abs(S[d]).sum()/(m/60)); s=np.sign(S[d]); s2=s[s!=0]; flip+=list(s2[1:]!=s2[:-1])
    f=lambda x:"none %.2f 15 %.2f 40 %.2f 90 %.2f"%tuple(np.mean(np.abs(x)==q) for q in (0,15,40,90))
    print("round %d+ | target in view: %s (n%d) | not: %s | big-turn %.0f deg/s, reversals %.2f"%(g+1,f(c["in"]),len(c["in"]),f(c["out"]),np.mean(path),np.mean(flip)))
