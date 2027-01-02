# 沙箱内（weston.sh 之后）：专服 + N 个离线客户端。inside.sh <播放列表> <地图> <客户端数>
set -u; list=${1:-fs_dm}; map=${2:-}; count=${3:-1}
export WINEDLLOVERRIDES='d3d11,dxgi=n;winemenubuilder.exe,mscoree,mshtml=d'
# 引擎有单实例锁，专服和每个客户端必须用不同的前缀；缺的从专服那份复制。
srv=/state/prefix-server
touch /share/start; echo $count > /share/count; sleep 1
python3 /tools/own.py server || exit
( cd /state/game-server; WINEDEBUG=fixme-all WINEPREFIX=$srv exec wine r5apex_ds.exe -noconsole -port 37015 -offline +net_useRandomKey 0 +sv_cheats 1 +launchplaylist "$list" ${map:++map $map} >/logs/server.log 2>&1 ) &
# 端口比地图早好几秒打开，等脚本初始化完再让客户端连，否则会超时退回菜单。
for i in $(seq 1 90); do grep -aqs "CODE_SCRIPT: _init" $(find /game/platform/logs -name script.log -newer /share/start) && break; sleep 1; done; sleep 2; echo "地图就绪 $(date +%T) ${i}s"
exec 6<>/share/ctl
# 引擎把 127.0.0.1 当进程内通道，必须经转发换成别的本机地址。
python3 -u /tools/udptap.py 37016 37015 >/logs/tap.log 2>&1 &
python3 -u /tools/rcon.py serve /share/rcon.sock 37015 /state/rcon.key >/logs/rcon-proxy.log 2>&1 &
python3 -u /tools/router.py /share/input.sock >/logs/router.log 2>&1 &
for n in $(seq 1 $count); do bash /tools/join.sh $n & sleep 4; done
echo ready
while IFS= read -r line <&6; do [ "$line" = quit ] && break; echo "> $line"; eval "$line" & done
for p in /state/prefix*; do WINEPREFIX=$p wineserver -k; WINEPREFIX=$p wineserver -w; done
