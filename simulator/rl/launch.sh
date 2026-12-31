set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p runs .work/tmp
export TMPDIR="$PWD/.work/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec "${R5C_PYTHON:-python3}" -B -u train.py
