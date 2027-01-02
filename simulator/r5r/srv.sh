# 宿主侧：只起专服验证脚本：srv.sh <播放列表> <地图>；编译失败几秒内返回
cd "$(dirname "$0")/.."; bash tools/try.sh $1 $2 0 2>/dev/null | tail -1
for i in $(seq 1 60); do grep -aqs "COMPILE ERROR" logs/server.log && { sleep .5; sed "s/\x1b\[[0-9;]*m//g" logs/server.log | grep -aA4 "COMPILE ERROR"; exit 1; }; grep -aqs "CODE_SCRIPT: _init" $(find game/platform/logs -name script.log -newer /dev/shm/r5r-g1/start) && break; sleep .5; done; sleep 3; bash tools/errs.sh 14
