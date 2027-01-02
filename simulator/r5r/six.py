"""六个客户端拼图 + 各自帧率 + 服务端状态。six.py [输出名]"""
import sys,time,os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[HERE,os.environ.get("R5C_LINUX",HERE+"/../linux")]  # clients.py 所在目录
import cv2,numpy as np; from rcon import connect; from clients import Client
d="/dev/shm/r5r-g1/"; c={n:Client("/dev/shm/r5r-g1",n) for n in range(1,7) if os.path.exists(d+("R5C-S31" if n==1 else f"client-{n}")+".shm")}
a={n:k.frames.read(size=(640,360)) for n,k in c.items()}; t=time.time(); time.sleep(2); b={n:k.frames.read(size=(640,360)) for n,k in c.items()}; t=time.time()-t
print("fps",{n:round((int(b[n][0])-int(a[n][0]))/t) for n in c})
im=[b[n][2][...,::-1] if n in b else np.zeros((360,640,3),np.uint8) for n in range(1,7)]
cv2.imwrite(f"{HERE}/../logs/{sys.argv[1] if len(sys.argv)>1 else 'six'}.jpg",cv2.vconcat([cv2.hconcat(im[:3]),cv2.hconcat(im[3:])]))
r=connect(); r.script('printt("STATE", GetGameState(), GetPlayerArray().len(), GetCurrentPlaylistName());'); print(*r.lines(.5),sep="\n")
r.script('foreach(p in GetPlayerArray()) printt("S",p.GetPlayerName(),p.GetTeam(),p.GetOrigin(),p.GetHealth(),p.GetShieldHealth(),IsAlive(p),p.p.availableMoney);'); print(*r.lines(.5),sep="\n")
