# 宿主侧：重开一局。try.sh <播放列表> <地图> <客户端数>；约 45 秒后返回
cd "$(dirname "$0")/.."; J=~/.local/bin/jb
old=$($J ls | grep "r5r-game.*running" | head -1 | awk '{print $1}'); [ -n "$old" ] && { $J kill $old | head -1; sleep 3; }
# 着色器缓存按“第几个进程”分文件，没编译过的编号只有几帧；用最完整的一份补齐其余编号（此时没有进程在用）
python3 - <<'P'
import glob,os,shutil
f=sorted(glob.glob("state/g1/home/.cache/nvidia/GLCache/*/*/*.bin"),key=os.path.getsize)
if f:
    b=f[-1]; d,n=os.path.split(b); n=int(n[:-4],16); low=min(int(os.path.basename(x)[:-4],16) for x in f if os.path.getsize(x)>1e8)
    for k in range(low,low+12,2):
        t=f"{d}/{k:x}"
        if k!=n and (not os.path.exists(t+".bin") or os.path.getsize(t+".bin")<.9*os.path.getsize(b)):
            for e in (".bin",".toc"): shutil.copyfile(b[:-4]+e,t+e)
            print("补着色器缓存",os.path.basename(t))
P
rm -rf logs/*; rm -f /dev/shm/r5r-g1/*.shm
$J submit -n r5r-game -g 6 --no-trace -- env GPU=6 bash $PWD/tools/box.sh g1 bash /weston.sh bash /tools/inside.sh ${1:-fs_dm} "${2:-mp_rr_arena_composite}" ${3:-1} | head -1
for i in $(seq 1 45); do sleep 1; [ $(ls /dev/shm/r5r-g1/*.shm 2>/dev/null | wc -l) -ge ${3:-1} ] && break; grep -aq 'Level not valid' logs/server.log 2>/dev/null && { grep -aA4 'COMPILE ERROR' logs/server.log | sed 's/\x1b\[[0-9;]*m//g'; exit 1; }; done; ls /dev/shm/r5r-g1/*.shm
