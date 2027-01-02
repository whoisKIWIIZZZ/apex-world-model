# 小队训练（默认 2v2、30 Hz）。需要 R5C_FRAMES、R5C_TOKEN；显卡不要和游戏共用。
set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p runs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="..:../linux:."
# 30 Hz 时每步转角是 60 Hz 的两倍，平滑系数按同样的时间常数换算（1 − 0.7²）。
export R5C_HZ="${R5C_HZ:-30}" R5C_TURN="${R5C_TURN:-0.222222}" R5C_SMOOTH="${R5C_SMOOTH:-0.5}"
export R5C_FOCAL="${R5C_FOCAL:-83.27}" R5C_GAIN="${R5C_GAIN:-0.6}" R5C_SCALE="${R5C_SCALE:-2}"
exec "${R5C_PYTHON:-python3}" -B -u squad_train.py
