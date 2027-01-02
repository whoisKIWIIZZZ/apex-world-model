# 沙箱内：启动（或重启）第 n 个客户端和它的键鼠代理。join.sh <编号>；宿主侧：echo "bash /tools/join.sh 2" > /dev/shm/r5r-g1/ctl
n=$1; p=/state/prefix-$n f=client-$n; [ $n = 1 ] && p=/state/prefix f=R5C-S31  # 帧文件名按 clients.py 的约定
export WINEDLLOVERRIDES='d3d11,dxgi=n;winemenubuilder.exe,mscoree,mshtml=d'
if [ -e $p/system.reg ]; then WINEPREFIX=$p wineserver -k; WINEPREFIX=$p wineserver -w; else cp -a /state/prefix-server $p; fi
cp -f /dxvk/x64/{d3d11,dxgi}.dll $p/drive_c/windows/system32/; mkdir -p /logs/dxvk-$n; rm -f /share/$f.shm
if ! pgrep -f "socket=/share/pa$n.sock" >/dev/null; then  # 没有声音设备，播放视频时会在 xaudio2_6 里空指针崩溃
  d=/state/scratch/pa$n; mkdir -p $d/cfg; rm -f /share/pa$n.sock
  PULSE_RUNTIME_PATH=$d XDG_CONFIG_HOME=$d/cfg pulseaudio -n --daemonize=no --exit-idle-time=-1 --use-pid-file=no --disable-shm=yes --log-level=error \
    -L "module-native-protocol-unix socket=/share/pa$n.sock auth-anonymous=1" -L "module-null-sink sink_name=game rate=48000 channels=2" >/logs/pulse-$n.log 2>&1 &
  for i in $(seq 1 20); do [ -S /share/pa$n.sock ] && break; sleep .2; done
fi
export WINEPREFIX=$p PULSE_SERVER=unix:/share/pa$n.sock OFFSCREEN_FRAMES=/share/$f.shm DXVK_LOG_PATH=/logs/dxvk-$n
( sleep 6; exec wine /python/python.exe -B -u -X utf8 'Z:\tools\input_agent.py' $((37200+n)) >/logs/input-$n.log 2>&1 ) &
# 视场角、鼠标灵敏度与训练用的常数一致（约 120°、每计数 0.0748°）；开镜改为按住
find $p/drive_c/users -path "*Apex_fnf*" \( -name profile.cfg -o -name settings.cfg \) -exec sed -i -E 's/^(cl_fovScale) .*/\1 "1.7"/;s/^(mouse_sensitivity) .*/\1 "1.7"/;s/"\+toggle_zoom"/"+zoom"/' {} +
python3 /tools/own.py $n && cd /state/game-$n || exit
exec wine explorer /desktop=c$n,1280x720 r5apex.exe -offline -windowed -noborder -w 1280 -h 720 -novid +fps_max 60 +eula_version_accepted 10 +net_useRandomKey 0 \
  +connect 127.0.0.2:37016 >/logs/client-$n.log 2>&1
