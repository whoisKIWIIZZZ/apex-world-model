# 训练端启动脚本（Linux）。R5C_WORK 指向受限 SSH 命令所连接的 socket 目录。
set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p runs
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export R5C_FOCAL="${R5C_FOCAL:-106.4}"
exec "${R5C_PYTHON:-python3}" -B -u duel_train.py
