set -eu
cd "$(dirname "$0")"
mkdir -p .work/tmp
export TMPDIR="$PWD/.work/tmp" UV_CACHE_DIR="$PWD/.work/uvcache"
# 依赖随包分发，游戏自带的 Python 和安装清单保持原样。
stage=$(mktemp -d "$PWD/.work/player.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
uv pip install --python-version 3.14.4 --python-platform x86_64-pc-windows-msvc \
    --target "$stage/deps" --only-binary :all: --link-mode copy \
    --index-url https://pypi.org/simple -r requirements-player.txt
mkdir -p "$stage/rl"
cp player.py game_window.py game_input.py frames.py controls.toml \
    start-player.cmd requirements-player.txt client.py arena.py scene.py \
    sim.sh "$stage/"
cp rl/actions.py "$stage/rl/"
(cd "$stage" && zip -q -r -1 "$stage.zip" .)
mv "$stage.zip" .work/r5c-player-win64.zip
