set -eu
cd "$(dirname "$0")"
test -S .work/simulator.sock || { echo '训练端尚未开始监听' >&2; exit 1; }
printf 'R5C/1\n'
exec nc -N -U .work/simulator.sock
