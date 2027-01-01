# 60 Hz 实时训练的启动脚本。需要 R5C_FRAMES 和 R5C_TOKEN；应独占一张显卡，和游戏同卡达不到 60 Hz。
set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p runs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# 一步 16.7 ms，每步转角取 150 ms 时的 1/27（最快约 107°/秒，原来是它的三倍，太晃）；已发出而未显示的转动会从误差里扣除，每步修正六成。
export R5C_FOCAL="${R5C_FOCAL:-83.27}" R5C_TURN="${R5C_TURN:-0.037037}"
export R5C_GAIN="${R5C_GAIN:-0.6}" R5C_SCALE="${R5C_SCALE:-2}"
exec "${R5C_PYTHON:-python3}" -B -u duel_realtime.py
