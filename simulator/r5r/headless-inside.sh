# 沙箱内：headless.sh 用
echo $1 > /share/count; export WINEDLLOVERRIDES='winemenubuilder.exe,mscoree,mshtml=d'
python3 /tools/own.py server || exit
python3 -u /tools/rcon.py serve /share/rcon.sock 37015 /state/rcon.key &
cd /state/game-server; WINEDEBUG=fixme-all WINEPREFIX=/state/prefix-server exec wine r5apex_ds.exe -noconsole -port 37015 -offline +net_useRandomKey 0 +sv_cheats 1 +launchplaylist fs_snd +map $2 >/state/logs/server.log 2>&1
