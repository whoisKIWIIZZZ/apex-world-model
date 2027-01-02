# 宿主侧：只有专服、没有客户端和画面的对局（假人由服务端控制，只用 CPU）。headless.sh <名字> <人数> [地图]
cd "$(dirname "$0")/.."; n=$1; mkdir -p state/$n/scratch/.X11-unix state/$n/logs /dev/shm/r5r-$n
[ -e state/$n/rcon.key ] || (umask 077; head -c 18 /dev/urandom | base64 | tr -d '/+=' > state/$n/rcon.key)
[ -e state/$n/prefix-server ] || cp -a state/g1/prefix-server state/$n/
~/.local/bin/jb submit -n r5r-$n -g cpu --no-trace -- bash $PWD/tools/box.sh $n bash /weston.sh bash /tools/headless-inside.sh $2 ${3:-mp_rr_arena_composite} | head -1
