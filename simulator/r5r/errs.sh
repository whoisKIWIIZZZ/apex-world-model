# 宿主侧：列出本局（start 之后）各进程的脚本错误，每种一次
cd "$(dirname "$0")/.."; for f in $(find game/platform/logs -name script.log -newer /dev/shm/r5r-g1/start); do echo "== $f $(grep -c . $f) 行"; grep -a "SCRIPT ERROR" -A8 $f | grep -aE "SCRIPT ERROR|FUNCTION" | sed 's/^\[2027[^S]*Script/Script/' | awk '!s[$0]++' | head -${1:-8} | cut -c1-170; done
