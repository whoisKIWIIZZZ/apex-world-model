# 客户端和训练都在本机时的启动脚本。需要 R5C_FRAMES（共享内存目录）和 R5C_TOKEN（服务端接口密钥文件）。
set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p runs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# 视场角 2.093 弧度；一步 50 ms，每步转角取三分之一。
export R5C_FOCAL="${R5C_FOCAL:-83.27}" R5C_TURN="${R5C_TURN:-0.333333}"
exec "${R5C_PYTHON:-python3}" -B -u duel_train.py
