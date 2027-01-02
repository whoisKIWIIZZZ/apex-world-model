"""沙箱内：建独立游戏目录 /state/game-<编号或 server>，其余全是指向 /game 的符号链接，只有要改的文件是自己的。
客户端：gamesdk.dll（离线占位身份号 9990000 → 9990000+n，否则专服当成重复账号）、offline_client.cfg（玩家名）。
专服：rcon_server.cfg（官方那份会把密码清空）。"""
import os,shutil,struct,sys
sys.path.insert(0,'/tools')
from arena import overlay
from pathlib import Path
who=sys.argv[1]; src,dst=Path("/game"),Path(f"/state/game-{who}"); own=overlay(Path("/game"),max(1,int(Path("/share/count").read_text())))  # 竞技场规则和播放列表，两端一致
if who=="server":
    c=(src/"platform/cfg/tools/rcon_server.cfg").read_text(); assert c.count('sv_rcon_password         ""')==1
    key=Path("/state/rcon.key").read_text().strip()
    own["platform/cfg/tools/rcon_server.cfg"]=(c.replace('sv_rcon_password         ""',f'sv_rcon_password         "{key}"')+'\nrcon_encryptframes "0"\nsv_rcon_useloopbacksocket "1"\nsv_rcon_sendlogs "1"\nsv_rcon_maxconnections "8"\nrcon_debug "1"\n').encode()
else:
    n=int(who); d=(src/"gamesdk.dll").read_bytes(); old=struct.pack("<I",9990000)
    if d.count(old)!=2: raise SystemExit("gamesdk.dll 版本变了，占位号不是两处，先重新核对")
    own["gamesdk.dll"]=d.replace(old,struct.pack("<I",9990000+n))
    c=(src/"platform/cfg/system/offline_client.cfg").read_text(); assert c.count('"unnamed"')==1
    own["platform/cfg/system/offline_client.cfg"]=c.replace('"unnamed"',f'"Player{n}"').encode()
shutil.rmtree(dst,ignore_errors=True)  # 只含符号链接和自己的副本，rmtree 不会跟随链接
def build(rel):
    (dst/rel).mkdir(parents=True,exist_ok=True)
    for e in (src/rel).iterdir():
        r=str((Path(rel)/e.name))
        if r in own: continue
        if e.is_dir() and any(k.startswith(r+"/") for k in own): build(r)
        else: (dst/r).symlink_to(e)
build("")
for r,b in own.items(): (dst/r).parent.mkdir(parents=True,exist_ok=True); (dst/r).write_bytes(b)
