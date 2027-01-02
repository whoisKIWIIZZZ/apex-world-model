# 沙箱内：在虚拟桌面 c<n> 上加入第 n 个客户端。join.sh <n> <宽> <高> <画质> [启动参数…]
n=$1 w=$2 h=$3 video=$4; shift 4; cd "$GAME"
bash /multi/linux/link_client.sh "$GAME" "$WINEPREFIX/drive_c/Games/r5c-clients/client-$n" || exit
[[ -S /frames/pa$n.sock ]] && pgrep -f "frames/pa$n.sock" >/dev/null || { bash /multi/pulse.sh $n >/multi/logs/pulse-$n.log 2>&1 & sleep 1; }
export PULSE_SERVER=unix:/frames/pa$n.sock
# 参数里有空格，经 cmd /c 直接传会被拆开，所以先写成批处理。
printf '@C:\\Games\\R5C-S31\\.r5c\\python\\python.exe -B -u -X utf8 Z:\\multi\\second_client.py join --game C:\\Games\\R5C-S31 --index %s --name Player%s --video=%s "--options=%s" > Z:\\multi\\logs\\join-%s.log 2>&1\r\n' \
  "$n" "$n" "$video" "-windowed -w $w -h $h +fps_max 60 +not_focus_sleep 0 $*" "$n" > /multi/logs/join-$n.cmd
exec wine explorer /desktop=c$n,${w}x$h cmd /c "Z:\\multi\\logs\\join-$n.cmd"
