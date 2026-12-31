set -eu
cd "$(dirname "$0")"
export R5C_ROOT="${R5C_ROOT:-C:/Games/R5C-S31}"
mkdir -p .work
export TMPDIR="$PWD/.work"
exec "$R5C_ROOT/.r5c/python/python.exe" -B -u -X utf8 arena.py
